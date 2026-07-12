import os
import argparse
import json
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from datasets.cell_dataset import CellDataset
from utils.logging_utils import setup_logger
from utils.seed_utils import seed_everything


class BaselineSegModel(nn.Module):
    """
    A simple baseline CNN segmentation model for Version 1.0.
    Maps 3-channel input to 1-channel binary segmentation prediction.
    """
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.decoder = nn.Sequential(
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 1, kernel_size=1)
        )

    def forward(self, x):
        features = self.encoder(x)
        logits = self.decoder(features)
        return logits


def compute_dice_coeff(preds: torch.Tensor, targets: torch.Tensor, threshold: float = 0.5, eps: float = 1e-6) -> float:
    """
    Computes BCE/Dice coefficient score for binary segmentation.
    """
    # Apply sigmoid and binarize
    probs = torch.sigmoid(preds)
    bin_preds = (probs > threshold).float()
    
    # Flatten
    bin_preds = bin_preds.view(-1)
    # Binarize targets (mask IDs > 0 represent cell instances)
    bin_targets = (targets > 0).float().view(-1)
    
    intersection = (bin_preds * bin_targets).sum()
    total = bin_preds.sum() + bin_targets.sum()
    
    dice = (2.0 * intersection + eps) / (total + eps)
    return dice.item()


def main():
    parser = argparse.ArgumentParser(description="GraphSegFM - Baseline Pipeline Entrypoint")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to config.yaml")
    parser.add_argument("--mock_run", action="store_true", help="Force mock mode with brief iterations for pipeline verification")
    parser.add_argument("--metrics_path", type=str, default=None, help="Output JSON file for training metrics")
    args = parser.parse_args()

    # Load Config
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    # Overwrite config values for mock run if specified
    if args.mock_run:
        config["training"]["epochs"] = 2
        config["data"]["batch_size"] = 2
        config["experiment"]["name"] = "mock_verification_run"

    # Setup seed
    seed_everything(config["experiment"]["seed"])

    # Setup logger
    logger = setup_logger(
        log_dir=config["training"]["log_dir"],
        experiment_name=config["experiment"]["name"]
    )

    logger.info("Initializing GraphSegFM Milestone 1 Baselines...")
    logger.info(f"Loaded config: {config}")

    # Build datasets
    device = torch.device("cuda" if torch.cuda.is_available() and config["experiment"]["use_gpu"] else "cpu")
    logger.info(f"Using compute device: {device}")

    logger.info("Loading Datasets...")
    train_dataset = CellDataset(config, split="train", mock_mode=args.mock_run)
    val_dataset = CellDataset(config, split="val", mock_mode=args.mock_run)

    train_loader = DataLoader(
        train_dataset,
        batch_size=config["data"]["batch_size"],
        shuffle=True,
        num_workers=config["data"]["num_workers"]
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config["data"]["batch_size"],
        shuffle=False,
        num_workers=config["data"]["num_workers"]
    )

    logger.info(f"Train Dataset Length: {len(train_dataset)} samples")
    logger.info(f"Val Dataset Length: {len(val_dataset)} samples")

    # Initialize model, optimizer, loss
    model = BaselineSegModel().to(device)
    optimizer = optim.Adam(
        model.parameters(), 
        lr=config["training"]["lr"], 
        weight_decay=config["training"].get("weight_decay", 0.0)
    )
    # Binary Cross Entropy with Logits Loss
    criterion = nn.BCEWithLogitsLoss()

    best_val_dice = 0.0
    best_epoch = 0
    checkpoint_dir = config["training"]["checkpoint_dir"]
    os.makedirs(checkpoint_dir, exist_ok=True)

    epochs = config["training"]["epochs"]
    logger.info(f"Starting Training for {epochs} epochs...")

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0
        
        for batch_idx, batch in enumerate(train_loader):
            images = batch["image"].to(device)
            # Binary masks for standard loss computation (0 = bg, >0 = fg)
            masks = (batch["mask"] > 0).float().to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, masks)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            
        avg_train_loss = epoch_loss / len(train_loader)

        # Validation
        if epoch % config["training"]["val_interval"] == 0:
            model.eval()
            val_loss = 0.0
            val_dice = 0.0
            
            with torch.no_grad():
                for batch in val_loader:
                    images = batch["image"].to(device)
                    masks = (batch["mask"] > 0).float().to(device)

                    outputs = model(images)
                    loss = criterion(outputs, masks)
                    val_loss += loss.item()
                    val_dice += compute_dice_coeff(outputs, masks)

            avg_val_loss = val_loss / len(val_loader)
            avg_val_dice = val_dice / len(val_loader)

            logger.info(
                f"Epoch [{epoch}/{epochs}] - "
                f"Train Loss: {avg_train_loss:.4f} | "
                f"Val Loss: {avg_val_loss:.4f} | "
                f"Val Dice: {avg_val_dice:.4f}"
            )

            # Save the best model
            if avg_val_dice > best_val_dice:
                best_val_dice = avg_val_dice
                best_epoch = epoch
                best_path = os.path.join(checkpoint_dir, "best_model.pth")
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_dice': best_val_dice,
                }, best_path)
                logger.info(f"New best model saved to {best_path} with Dice: {best_val_dice:.4f}")
        else:
            logger.info(f"Epoch [{epoch}/{epochs}] - Train Loss: {avg_train_loss:.4f}")

        # Regular checkpoints
        if epoch % config["training"]["save_interval"] == 0:
            regular_path = os.path.join(checkpoint_dir, f"model_epoch_{epoch}.pth")
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
            }, regular_path)
            logger.info(f"Model checkpoint saved to {regular_path}")

    if args.metrics_path:
        metrics = {
            "dataset_name": config["data"]["dataset_name"],
            "checkpoint_dir": checkpoint_dir,
            "best_epoch": best_epoch,
            "best_val_dice": best_val_dice,
            "epochs": epochs,
            "batch_size": config["data"]["batch_size"],
            "val_interval": config["training"]["val_interval"],
            "save_interval": config["training"]["save_interval"],
        }
        with open(args.metrics_path, "w") as f:
            json.dump(metrics, f, indent=2)
        logger.info(f"Training metrics saved to: {args.metrics_path}")

    logger.info("Training complete.")


if __name__ == "__main__":
    main()
