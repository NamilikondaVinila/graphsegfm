import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Tuple, Dict


class TrainingEngine:
    """
    Orchestrates model training, validation, and checkpoint management.
    """
    def __init__(self,
                 model: nn.Module,
                 optimizer: torch.optim.Optimizer,
                 criterion: nn.Module,
                 device: torch.device,
                 logger=None):
        self.model = model
        self.optimizer = optimizer
        self.criterion = criterion
        self.device = device
        self.logger = logger

    def train_epoch(self, train_loader: DataLoader) -> float:
        """
        Runs one training epoch.
        Args:
            train_loader: DataLoader for training set
        Returns:
            Average loss for the epoch
        """
        self.model.train()
        total_loss = 0.0
        
        for batch_idx, batch in enumerate(train_loader):
            images = batch["image"].to(self.device)
            masks = (batch["mask"] > 0).float().to(self.device)
            
            self.optimizer.zero_grad()
            outputs = self.model(images)
            loss = self.criterion(outputs, masks)
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            
            if self.logger and (batch_idx + 1) % 10 == 0:
                self.logger.info(f"Batch [{batch_idx + 1}/{len(train_loader)}] Loss: {loss.item():.4f}")
        
        avg_loss = total_loss / len(train_loader)
        return avg_loss

    def validate(self, val_loader: DataLoader, metric_fn=None) -> Dict[str, float]:
        """
        Runs validation loop.
        Args:
            val_loader: DataLoader for validation set
            metric_fn: Optional function to compute additional metrics
        Returns:
            dict with validation metrics
        """
        self.model.eval()
        total_loss = 0.0
        total_metric = 0.0
        
        with torch.no_grad():
            for batch in val_loader:
                images = batch["image"].to(self.device)
                masks = (batch["mask"] > 0).float().to(self.device)
                
                outputs = self.model(images)
                loss = self.criterion(outputs, masks)
                total_loss += loss.item()
                
                if metric_fn:
                    metric = metric_fn(outputs, masks)
                    total_metric += metric
        
        avg_loss = total_loss / len(val_loader)
        avg_metric = total_metric / len(val_loader) if metric_fn else None
        
        return {
            "loss": avg_loss,
            "metric": avg_metric
        }

    def save_checkpoint(self, checkpoint_path: str, epoch: int, best_metric: float = None):
        """
        Saves model checkpoint.
        """
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_metric': best_metric
        }
        torch.save(checkpoint, checkpoint_path)
        if self.logger:
            self.logger.info(f"Checkpoint saved to {checkpoint_path}")

    def load_checkpoint(self, checkpoint_path: str):
        """
        Loads model checkpoint.
        """
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        if self.logger:
            self.logger.info(f"Checkpoint loaded from {checkpoint_path}")
        return checkpoint.get('epoch', 0)


class EarlyStopping:
    """
    Implements early stopping to prevent overfitting.
    """
    def __init__(self, patience: int = 5, min_delta: float = 0.0, mode: str = 'min'):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode  # 'min' or 'max'
        self.best_value = float('inf') if mode == 'min' else float('-inf')
        self.counter = 0
        self.should_stop = False

    def __call__(self, current_value: float) -> bool:
        """
        Checks if training should stop.
        Returns True if should stop.
        """
        if self.mode == 'min':
            improved = current_value < self.best_value - self.min_delta
        else:
            improved = current_value > self.best_value + self.min_delta
        
        if improved:
            self.best_value = current_value
            self.counter = 0
        else:
            self.counter += 1
        
        self.should_stop = self.counter >= self.patience
        return self.should_stop


class LearningRateScheduler:
    """
    Adjusts learning rate during training.
    """
    def __init__(self, optimizer: torch.optim.Optimizer, lr_init: float, strategy: str = 'constant'):
        self.optimizer = optimizer
        self.lr_init = lr_init
        self.strategy = strategy
        self.epoch = 0

    def step(self):
        """Update learning rate for current epoch."""
        if self.strategy == 'constant':
            new_lr = self.lr_init
        elif self.strategy == 'exponential_decay':
            new_lr = self.lr_init * (0.9 ** self.epoch)
        elif self.strategy == 'step_decay':
            new_lr = self.lr_init * (0.1 ** (self.epoch // 10))
        else:
            new_lr = self.lr_init
        
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = new_lr
        
        self.epoch += 1
        return new_lr
