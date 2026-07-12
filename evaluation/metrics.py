import numpy as np
import torch
from sklearn.metrics import f1_score, precision_score, recall_score, confusion_matrix
from typing import Dict, Tuple


class SegmentationMetrics:
    """
    Computes segmentation quality metrics.
    """
    
    @staticmethod
    def dice_coefficient(preds: torch.Tensor, targets: torch.Tensor, threshold: float = 0.5, eps: float = 1e-6) -> float:
        """
        Computes Dice coefficient (F1 score).
        """
        probs = torch.sigmoid(preds)
        binary_preds = (probs > threshold).float()
        binary_targets = (targets > 0).float()
        
        intersection = (binary_preds * binary_targets).sum()
        total = binary_preds.sum() + binary_targets.sum()
        
        dice = (2.0 * intersection + eps) / (total + eps)
        return dice.item()

    @staticmethod
    def iou_score(preds: torch.Tensor, targets: torch.Tensor, threshold: float = 0.5, eps: float = 1e-6) -> float:
        """
        Computes Intersection over Union (IoU).
        """
        probs = torch.sigmoid(preds)
        binary_preds = (probs > threshold).float()
        binary_targets = (targets > 0).float()
        
        intersection = (binary_preds * binary_targets).sum()
        union = (binary_preds + binary_targets).sum() - intersection
        
        iou = (intersection + eps) / (union + eps)
        return iou.item()

    @staticmethod
    def precision_recall_f1(preds: torch.Tensor, targets: torch.Tensor, threshold: float = 0.5) -> Dict[str, float]:
        """
        Computes precision, recall, and F1 score.
        """
        probs = torch.sigmoid(preds)
        binary_preds = (probs > threshold).float().cpu().numpy().flatten()
        binary_targets = (targets > 0).float().cpu().numpy().flatten()
        
        precision = precision_score(binary_targets, binary_preds, zero_division=0)
        recall = recall_score(binary_targets, binary_preds, zero_division=0)
        f1 = f1_score(binary_targets, binary_preds, zero_division=0)
        
        return {
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1)
        }


class CalibrationMetrics:
    """
    Computes confidence calibration metrics.
    """
    
    @staticmethod
    def expected_calibration_error(confidences: np.ndarray, accuracies: np.ndarray, num_bins: int = 10) -> float:
        """
        Computes Expected Calibration Error (ECE).
        Lower values indicate better calibration.
        """
        bins = np.linspace(0, 1, num_bins + 1)
        ece = 0.0
        
        for i in range(num_bins):
            mask = (confidences >= bins[i]) & (confidences < bins[i + 1])
            if mask.sum() > 0:
                bin_confidence = confidences[mask].mean()
                bin_accuracy = accuracies[mask].mean()
                ece += np.abs(bin_confidence - bin_accuracy) * mask.sum() / len(confidences)
        
        return float(ece)

    @staticmethod
    def maximum_calibration_error(confidences: np.ndarray, accuracies: np.ndarray) -> float:
        """
        Computes Maximum Calibration Error (MCE).
        """
        num_bins = 10
        bins = np.linspace(0, 1, num_bins + 1)
        mce = 0.0
        
        for i in range(num_bins):
            mask = (confidences >= bins[i]) & (confidences < bins[i + 1])
            if mask.sum() > 0:
                bin_confidence = confidences[mask].mean()
                bin_accuracy = accuracies[mask].mean()
                mce = max(mce, np.abs(bin_confidence - bin_accuracy))
        
        return float(mce)

    @staticmethod
    def brier_score(confidences: np.ndarray, targets: np.ndarray) -> float:
        """
        Computes Brier score for probability calibration.
        Lower values are better.
        """
        brier = np.mean((confidences - targets) ** 2)
        return float(brier)

    @staticmethod
    def negative_log_likelihood(confidences: np.ndarray, targets: np.ndarray, eps: float = 1e-7) -> float:
        """
        Computes negative log-likelihood.
        Lower values indicate better calibration.
        """
        confidences = np.clip(confidences, eps, 1 - eps)
        nll = -np.mean(targets * np.log(confidences) + (1 - targets) * np.log(1 - confidences))
        return float(nll)


class ExecutionMetrics:
    """
    Computes execution/inference metrics.
    """
    
    @staticmethod
    def inference_time(num_samples: int, elapsed_time: float) -> Dict[str, float]:
        """
        Computes inference time statistics.
        """
        return {
            "total_time_sec": float(elapsed_time),
            "avg_time_per_sample_ms": float(elapsed_time / num_samples * 1000),
            "throughput_samples_per_sec": float(num_samples / elapsed_time)
        }

    @staticmethod
    def memory_usage(model: torch.nn.Module) -> Dict[str, float]:
        """
        Estimates model memory usage.
        """
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        # Approximate memory in MB (assuming float32)
        param_memory_mb = (total_params * 4) / (1024 ** 2)
        
        return {
            "total_parameters": int(total_params),
            "trainable_parameters": int(trainable_params),
            "model_size_mb": float(param_memory_mb)
        }


class BatchMetrics:
    """
    Aggregates metrics across batches.
    """
    
    def __init__(self):
        self.metrics = {}

    def add(self, key: str, value: float):
        """Add a metric value."""
        if key not in self.metrics:
            self.metrics[key] = []
        self.metrics[key].append(value)

    def get_aggregated(self) -> Dict[str, float]:
        """Get aggregated statistics."""
        aggregated = {}
        for key, values in self.metrics.items():
            aggregated[f"{key}_mean"] = float(np.mean(values))
            aggregated[f"{key}_std"] = float(np.std(values))
            aggregated[f"{key}_min"] = float(np.min(values))
            aggregated[f"{key}_max"] = float(np.max(values))
        return aggregated

    def reset(self):
        """Reset all metrics."""
        self.metrics = {}
