import os
import argparse
import json
import yaml
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

from datasets.cell_dataset import CellDataset
from train import BaselineSegModel, compute_dice_coeff
from utils.logging_utils import setup_logger


def save_visualization(image_tensor: torch.Tensor, mask_tensor: torch.Tensor, pred_tensor: torch.Tensor, save_path: str, dice_score: float):
    """
    Saves a comparison figure showing: Preprocessed Image, Ground Truth, Predicted Mask.
    """
    # Convert image tensor back to numpy HWC format for plotting
    img_np = image_tensor.permute(1, 2, 0).cpu().numpy()
    
    # Handle normalizations (bring img within [0, 1] range for pyplot)
    img_min = img_np.min()
    img_max = img_np.max()
    if img_max - img_min > 0:
        img_np = (img_np - img_min) / (img_max - img_min)
    else:
        img_np = np.zeros_like(img_np)
        
    mask_np = mask_tensor.squeeze().cpu().numpy()
    pred_np = torch.sigmoid(pred_tensor).squeeze().cpu().numpy()
    pred_binary = (pred_np > 0.5).astype(np.float32)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    axes[0].imshow(img_np)
    axes[0].set_title("Input Image")
    axes[0].axis("off")
    
    # Show mask using a custom colormap or gray
    axes[1].imshow(mask_np > 0, cmap="gray")
    axes[1].set_title("Ground Truth Mask")
    axes[1].axis("off")
    
    axes[2].imshow(pred_binary, cmap="gray")
    axes[2].set_title(f"Predicted Mask (Dice: {dice_score:.4f})")
    axes[2].axis("off")
    
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight", dpi=150)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="GraphSegFM - Baseline Evaluation and Visualizer")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to config.yaml")
    parser.add_argument("--mock_run", action="store_true", help="Force mock mode with validation loader parameters")
    parser.add_argument("--results_path", type=str, default=None, help="Save evaluation metrics to JSON")
    args = parser.parse_args()

    # Load Config
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    if args.mock_run:
        config["experiment"]["name"] = "mock_verification_eval"

    # Setup logger
    logger = setup_logger(
        log_dir=config["training"]["log_dir"],
        experiment_name=f"{config['experiment']['name']}_eval"
    )

    logger.info("Initializing GraphSegFM Evaluation & Visualizer...")

    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() and config["experiment"]["use_gpu"] else "cpu")
    logger.info(f"Using compute device: {device}")

    # Build validation dataset
    val_dataset = CellDataset(config, split="val", mock_mode=args.mock_run)
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=1,  # Predict sample by sample for easy visualization mapping
        shuffle=False,
        num_workers=0
    )
    logger.info(f"Validation Dataset length: {len(val_dataset)}")

    # Initialize model and load checkpoint
    model = BaselineSegModel().to(device)
    checkpoint_path = os.path.join(config["training"]["checkpoint_dir"], "best_model.pth")

    if not os.path.exists(checkpoint_path):
        logger.error(f"Checkpoint file not found at: {checkpoint_path}. Please run train.py first!")
        return

    logger.info(f"Loading checkpoint weights from: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # Create visualization output directory
    output_vis_dir = os.path.join(config["training"]["log_dir"].replace("logs", ""), "val_results")
    os.makedirs(output_vis_dir, exist_ok=True)
    logger.info(f"Visualizations will be saved to: {output_vis_dir}")

    total_dice = 0.0
    criterion = nn.BCEWithLogitsLoss()
    total_loss = 0.0

    with torch.no_grad():
        for idx, batch in enumerate(val_loader):
            images = batch["image"].to(device)
            masks = (batch["mask"] > 0).float().to(device)
            sample_id = batch["id"][0]

            outputs = model(images)
            loss = criterion(outputs, masks)
            dice = compute_dice_coeff(outputs, masks)

            total_loss += loss.item()
            total_dice += dice

            # Save plot comparison
            save_path = os.path.join(output_vis_dir, f"comparison_{sample_id}.png")
            save_visualization(
                image_tensor=batch["image"][0],
                mask_tensor=batch["mask"][0],
                pred_tensor=outputs[0],
                save_path=save_path,
                dice_score=dice
            )
            logger.info(f"[{idx+1}/{len(val_loader)}] Sample {sample_id} - Dice: {dice:.4f} | Saved: {save_path}")

    avg_loss = total_loss / len(val_loader)
    avg_dice = total_dice / len(val_loader)
    logger.info(f"=== Evaluation Complete ===")
    logger.info(f"Average Val Loss: {avg_loss:.4f}")
    logger.info(f"Average Val Dice Score: {avg_dice:.4f}")

    if args.results_path:
        results = {
            "dataset_name": config["data"]["dataset_name"],
            "checkpoint_path": checkpoint_path,
            "avg_loss": float(avg_loss),
            "avg_dice": float(avg_dice),
            "num_samples": len(val_loader),
            "results_dir": output_vis_dir,
        }
        with open(args.results_path, "w") as f:
            json.dump(results, f, indent=2)
        logger.info(f"Evaluation results saved to: {args.results_path}")


if __name__ == "__main__":
    main()
