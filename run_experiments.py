import argparse
import json
import os
import subprocess
import sys
import tempfile
import yaml
from datetime import datetime


def load_config(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def save_temp_config(config: dict, base_dir: str, dataset_name: str) -> str:
    temp_dir = tempfile.mkdtemp(dir=base_dir)
    config_path = os.path.join(temp_dir, f"config_{dataset_name}.yaml")
    with open(config_path, "w") as f:
        yaml.safe_dump(config, f)
    return config_path


def has_dataset(root: str, dataset_name: str) -> bool:
    dataset_root = os.path.join(root, dataset_name)
    for split in ["train", "val"]:
        images_dir = os.path.join(dataset_root, split, "images")
        masks_dir = os.path.join(dataset_root, split, "masks")
        if not os.path.isdir(images_dir) or not os.path.isdir(masks_dir):
            return False
    return True


def run_command(args_list, working_dir: str):
    result = subprocess.run(args_list, cwd=working_dir, capture_output=True, text=True)
    if result.returncode != 0:
        print("ERROR running command:", " ".join(args_list))
        print(result.stdout)
        print(result.stderr)
        raise RuntimeError(f"Command failed with exit code {result.returncode}")
    return result.stdout


def main():
    parser = argparse.ArgumentParser(description="Run GraphSegFM experiments on multiple datasets")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Base config file path")
    parser.add_argument("--data_root", type=str, default="datasets", help="Root folder containing datasets")
    parser.add_argument("--datasets", nargs="+", default=["monuseg", "tnbc", "pannuke", "ctc"], help="Datasets to run")
    parser.add_argument("--output", type=str, default="outputs/experiment_results.json", help="Summary JSON output path")
    parser.add_argument("--skip_missing", action="store_true", help="Skip datasets that are not present instead of crashing")
    parser.add_argument("--epochs", type=int, default=None, help="Override number of training epochs")
    parser.add_argument("--batch_size", type=int, default=None, help="Override batch size")
    args = parser.parse_args()

    base_config = load_config(args.config)
    results = []
    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    for dataset_name in args.datasets:
        dataset_name = dataset_name.lower()
        print(f"\n=== Running experiment for dataset: {dataset_name} ===")

        if not has_dataset(args.data_root, dataset_name):
            message = f"Dataset '{dataset_name}' not found or missing expected train/val splits under {args.data_root}."
            if args.skip_missing:
                print(message)
                continue
            raise FileNotFoundError(message)

        config = base_config.copy()
        config["data"] = config.get("data", {}).copy()
        config["data"]["dataset_name"] = dataset_name
        config["data"]["data_dir"] = args.data_root

        if args.epochs is not None:
            config["training"]["epochs"] = args.epochs

        if args.batch_size is not None:
            config["data"]["batch_size"] = args.batch_size

        temp_config_path = save_temp_config(config, os.getcwd(), dataset_name)
        dataset_output_dir = os.path.join("outputs", "experiments", dataset_name)
        os.makedirs(dataset_output_dir, exist_ok=True)

        train_metrics_path = os.path.join(dataset_output_dir, "train_metrics.json")
        eval_results_path = os.path.join(dataset_output_dir, "eval_results.json")

        train_cmd = [sys.executable, "train.py", "--config", temp_config_path, "--metrics_path", train_metrics_path]
        eval_cmd = [sys.executable, "eval.py", "--config", temp_config_path, "--results_path", eval_results_path]

        print(f"Running training for {dataset_name}...")
        run_command(train_cmd, os.getcwd())

        print(f"Running evaluation for {dataset_name}...")
        run_command(eval_cmd, os.getcwd())

        with open(train_metrics_path, "r") as f:
            train_metrics = json.load(f)
        with open(eval_results_path, "r") as f:
            eval_results = json.load(f)

        summary = {
            "dataset_name": dataset_name,
            "train_metrics": train_metrics,
            "eval_results": eval_results,
            "timestamp": datetime.now().isoformat(),
        }
        results.append(summary)

    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n=== Experiment summary saved to {args.output} ===")


if __name__ == "__main__":
    main()
