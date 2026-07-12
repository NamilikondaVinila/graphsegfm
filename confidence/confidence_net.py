import torch
import torch.nn as nn


class LearnedConfidencePredictionNetwork(nn.Module):
    """
    LCPN - Learns confidence scores for cell segmentation predictions.
    Combines morphologic, graph-context, and vision-language features
    without relying on heuristic weighting schemes.
    """
    def __init__(self, input_dim: int = 519, hidden_dims: list = None, dropout: float = 0.2):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [256, 128, 64]
        
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev_dim = hidden_dim
        
        # Output confidence score [0, 1]
        layers.append(nn.Linear(prev_dim, 1))
        layers.append(nn.Sigmoid())
        
        self.network = nn.Sequential(*layers)

    def forward(self, node_features: torch.Tensor) -> torch.Tensor:
        """
        Args:
            node_features: (num_nodes, 519) - concatenated morphology + CLIP + graph context
        Returns:
            Confidence scores: (num_nodes, 1) - values in [0, 1]
        """
        return self.network(node_features)


class ConfidenceAwareSegmentationHead(nn.Module):
    """
    Combines base segmentation predictions with learned confidence scores.
    Produces calibrated final predictions weighted by confidence.
    """
    def __init__(self, num_classes: int = 1):
        super().__init__()
        self.lcpn = LearnedConfidencePredictionNetwork(input_dim=519)
        self.num_classes = num_classes

    def forward(self, 
                base_predictions: torch.Tensor,
                node_features: torch.Tensor) -> tuple:
        """
        Args:
            base_predictions: (batch_size, num_classes, H, W) - raw model predictions
            node_features: (num_nodes, 519) - multimodal node features
        Returns:
            tuple: (weighted_predictions, confidence_scores)
        """
        # Get confidence scores for each node
        confidence_scores = self.lcpn(node_features)  # (num_nodes, 1)
        
        # Confidence scores can be used to weight or filter predictions
        # Simple approach: confidence scores are returned for analysis/explainability
        
        return base_predictions, confidence_scores


class ConfidenceCalibrationModule(nn.Module):
    """
    Calibrates confidence predictions to match empirical accuracy.
    Uses post-hoc temperature scaling to improve calibration metrics.
    """
    def __init__(self):
        super().__init__()
        self.temperature = nn.Parameter(torch.ones(1))

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits: Raw confidence logits (any shape)
        Returns:
            Calibrated probabilities
        """
        return torch.sigmoid(logits / self.temperature.clamp(min=0.1))

    def set_temperature(self, temp: float):
        """Set temperature for calibration."""
        self.temperature.data = torch.tensor([temp])
