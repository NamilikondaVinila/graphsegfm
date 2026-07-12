import torch
import torch.nn as nn


class NodeFeatureAggregator(nn.Module):
    """
    Aggregates multimodal node features from morphology, CLIP embeddings, and graph context.
    Combines local cell properties with global graph-based reasoning signals.
    """
    def __init__(self, morph_dim: int = 7, clip_dim: int = 512, graph_context_dim: int = 128):
        super().__init__()
        self.morph_dim = morph_dim
        self.clip_dim = clip_dim
        self.graph_context_dim = graph_context_dim
        
        total_input_dim = morph_dim + clip_dim + graph_context_dim
        
        # Feature fusion network
        self.fusion = nn.Sequential(
            nn.Linear(total_input_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.ReLU()
        )
        
        self.output_dim = 128

    def forward(self, 
                morph_features: torch.Tensor,
                clip_features: torch.Tensor,
                graph_context: torch.Tensor) -> torch.Tensor:
        """
        Args:
            morph_features: (num_nodes, 7) - morphological features
            clip_features: (num_nodes, 512) - CLIP embeddings
            graph_context: (num_nodes, graph_context_dim) - graph-based context
        Returns:
            Aggregated features: (num_nodes, 128)
        """
        combined = torch.cat([morph_features, clip_features, graph_context], dim=1)
        aggregated = self.fusion(combined)
        return aggregated


class ContextAwareFeatureExtractor(nn.Module):
    """
    Extracts context-aware features from neighborhoods.
    Computes statistics (mean, std, max) of neighbor features and spatial properties.
    """
    def __init__(self):
        super().__init__()

    def forward(self, 
                node_features: torch.Tensor,
                edge_index: torch.Tensor,
                centroids: torch.Tensor) -> torch.Tensor:
        """
        Args:
            node_features: (num_nodes, feature_dim)
            edge_index: (2, num_edges)
            centroids: (num_nodes, 2) - [x, y] coordinates
        Returns:
            Context features: (num_nodes, 128)
        """
        num_nodes = node_features.shape[0]
        device = node_features.device
        
        # Build adjacency for each node
        context_features = []
        
        for node_id in range(num_nodes):
            # Find neighbors
            neighbors = edge_index[1][edge_index[0] == node_id].tolist()
            
            if len(neighbors) == 0:
                # No neighbors - use zero context
                context_feat = torch.zeros(128, device=device)
            else:
                neighbor_feats = node_features[neighbors]
                
                # Compute aggregate statistics
                mean_feat = neighbor_feats.mean(dim=0)
                std_feat = neighbor_feats.std(dim=0) + 1e-6
                max_feat = neighbor_feats.max(dim=0)[0]
                
                # Spatial statistics (distances to neighbors)
                neighbor_cents = centroids[neighbors]
                node_cent = centroids[node_id:node_id+1]
                distances = torch.norm(neighbor_cents - node_cent, dim=1)
                
                mean_dist = distances.mean()
                std_dist = distances.std() + 1e-6
                max_dist = distances.max()
                
                # Concatenate and project
                context_stats = torch.cat([
                    mean_feat[:16],  # First 16 dims from mean
                    std_feat[:16],   # First 16 dims from std
                    max_feat[:16],   # First 16 dims from max
                    torch.tensor([mean_dist, std_dist, max_dist, float(len(neighbors))], device=device)
                ], dim=0)[:128]  # Pad or truncate to 128
                
                # Pad if necessary
                if context_stats.shape[0] < 128:
                    context_stats = torch.cat([
                        context_stats,
                        torch.zeros(128 - context_stats.shape[0], device=device)
                    ], dim=0)
                
                context_feat = context_stats
            
            context_features.append(context_feat)
        
        return torch.stack(context_features, dim=0)  # (num_nodes, 128)
