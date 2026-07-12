import os
import sys
import tempfile
import pytest
import numpy as np
import torch
import yaml
import cv2

from preprocessing.image_prep import normalize_image, apply_clahe, resize_image_and_mask
from datasets.cell_dataset import CellDataset
from train import BaselineSegModel, compute_dice_coeff, main as train_main


def test_image_preprocessing():
    # Test normalization
    dummy_img = np.array([[10, 20], [30, 40]], dtype=np.uint8)
    norm_minmax = normalize_image(dummy_img, norm_type="min_max")
    assert np.min(norm_minmax) == 0.0
    assert np.max(norm_minmax) == 1.0

    norm_zscore = normalize_image(dummy_img, norm_type="z_score")
    assert np.isclose(np.mean(norm_zscore), 0.0, atol=1e-6)

    # Test CLAHE (RGB image shape)
    dummy_rgb = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
    clahe_rgb = apply_clahe(dummy_rgb, clip_limit=2.0)
    assert clahe_rgb.shape == dummy_rgb.shape
    assert clahe_rgb.dtype == np.uint8

    # Test resizing
    dummy_mask = np.zeros((32, 32), dtype=np.uint8)
    resized_img, resized_mask = resize_image_and_mask(dummy_rgb, dummy_mask, (128, 128))
    assert resized_img.shape == (128, 128, 3)
    assert resized_mask.shape == (128, 128)


def test_cell_dataset_mock():
    config = {
        "experiment": {"seed": 42},
        "data": {
            "dataset_name": "mock",
            "data_dir": "datasets/none",
            "image_size": [128, 128],
            "batch_size": 2,
            "num_workers": 0
        },
        "preprocessing": {
            "normalize": True,
            "normalize_type": "min_max",
            "clahe": True,
            "clahe_clip_limit": 2.0,
            "clahe_grid_size": [8, 8]
        }
    }

    dataset = CellDataset(config=config, split="train", mock_mode=True)
    assert len(dataset) == 20

    sample = dataset[0]
    assert "image" in sample
    assert "mask" in sample
    assert "image_path" in sample
    assert "id" in sample

    assert sample["image"].shape == (3, 128, 128)
    assert sample["mask"].shape == (1, 128, 128)


def test_dataset_name_resolution():
    temp_root = tempfile.mkdtemp()
    dataset_dir = os.path.join(temp_root, "pannuke", "train")
    images_dir = os.path.join(dataset_dir, "images")
    masks_dir = os.path.join(dataset_dir, "masks")
    os.makedirs(images_dir, exist_ok=True)
    os.makedirs(masks_dir, exist_ok=True)

    img_path = os.path.join(images_dir, "sample.png")
    mask_path = os.path.join(masks_dir, "sample.png")
    cv2.imwrite(img_path, np.zeros((32, 32, 3), dtype=np.uint8))
    cv2.imwrite(mask_path, np.zeros((32, 32), dtype=np.uint8))

    config = {
        "experiment": {"seed": 42},
        "data": {
            "dataset_name": "pannuke",
            "data_dir": temp_root,
            "image_size": [128, 128],
            "batch_size": 2,
            "num_workers": 0
        },
        "preprocessing": {
            "normalize": True,
            "normalize_type": "min_max",
            "clahe": True,
            "clahe_clip_limit": 2.0,
            "clahe_grid_size": [8, 8]
        }
    }

    dataset = CellDataset(config=config, split="train", mock_mode=False)
    assert dataset.dataset_name == "pannuke"
    assert len(dataset) == 1


def test_baseline_seg_model():
    model = BaselineSegModel()
    dummy_input = torch.randn(2, 3, 128, 128)
    output = model(dummy_input)
    assert output.shape == (2, 1, 128, 128)


def test_compute_dice_coeff():
    # Complete match
    preds = torch.tensor([[[[10.0, 10.0], [-10.0, -10.0]]]]) # sigmoid > 0.5 for >=0.0
    targets = torch.tensor([[[[1, 1], [0, 0]]]])
    dice = compute_dice_coeff(preds, targets)
    assert pytest.approx(dice) == 1.0

    # No match
    preds = torch.tensor([[[[-10.0, -10.0], [-10.0, -10.0]]]])
    targets = torch.tensor([[[[1, 1], [1, 1]]]])
    dice = compute_dice_coeff(preds, targets)
    assert dice < 0.1  # should be near 0 (using eps)


def test_end_to_end_mock_train(monkeypatch):
    # Create temporary config
    config = {
        "experiment": {
            "name": "pytest_verification",
            "seed": 42,
            "use_gpu": False
        },
        "data": {
            "dataset_name": "mock",
            "data_dir": "datasets/none",
            "image_size": [64, 64],
            "batch_size": 2,
            "val_split": 0.2,
            "num_workers": 0
        },
        "preprocessing": {
            "normalize": True,
            "normalize_type": "min_max",
            "clahe": True
        },
        "training": {
            "epochs": 1,
            "lr": 0.01,
            "checkpoint_dir": tempfile.mkdtemp(),
            "log_dir": tempfile.mkdtemp(),
            "val_interval": 1,
            "save_interval": 1
        }
    }

    # Write configs file
    temp_dir = tempfile.mkdtemp()
    config_path = os.path.join(temp_dir, "test_config.yaml")
    with open(config_path, "w") as f:
        yaml.dump(config, f)

    # Mock sys.argv to point to temp config and mock run
    test_args = ["train.py", "--config", config_path, "--mock_run"]
    monkeypatch.setattr(sys, "argv", test_args)

    # Running main should succeed without throwing exceptions
    try:
        train_main()
    except Exception as e:
        pytest.fail(f"Mock training execution failed: {e}")
