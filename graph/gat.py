import torch
import torch.nn as nn
import torch.nn.functional as F


class GraphAttentionLayer(nn.Module):
    """
    Graph Attention Network (GAT) layer for cell-to-cell reasoning.
    Computes attention weights between nodes and aggregates neighbor features.
    """
    def __init__(self, in_features: int, out_features: int, dropout: float = 0.1, concat: bool = True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.dropout = dropout
        self.concat = concat

        # Linear transformation
        self.W = nn.Linear(in_features, out_features)
        
        # Attention coefficients
        self.a = nn.Linear(2 * out_features, 1)
        
        self.leaky_relu = nn.LeakyReLU(0.2)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Node features, shape (num_nodes, in_features)
            edge_index: Edge connections, shape (2, num_edges)
        Returns:
            Updated node features, shape (num_nodes, out_features)
        """
        # Linear transformation
        h = self.W(x)  # (num_nodes, out_features)

        # Self-attention mechanism
        edge_src, edge_dst = edge_index
        
        # Attention logits
        a_input = torch.cat([h[edge_src], h[edge_dst]], dim=1)  # (num_edges, 2 * out_features)
        e = self.leaky_relu(self.a(a_input))  # (num_edges, 1)
        
        # Softmax attention weights per node
        attention = torch.zeros(x.shape[0], x.shape[0], device=x.device, dtype=x.dtype)
        attention[edge_src, edge_dst] = e.squeeze(1)
        
        # Apply softmax per destination node
        attention = F.softmax(attention, dim=0)
        
        # Apply dropout
        attention = F.dropout(attention, p=self.dropout, training=self.training)
        
        # Aggregate neighbor features
        out = torch.matmul(attention, h)  # (num_nodes, out_features)

        return out


class MultiHeadGATLayer(nn.Module):
    """
    Multi-head Graph Attention layer with multiple attention heads.
    """
    def __init__(self, in_features: int, out_features: int, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.num_heads = num_heads
        self.out_features = out_features
        
        assert out_features % num_heads == 0, "out_features must be divisible by num_heads"
        self.head_dim = out_features // num_heads

        self.heads = nn.ModuleList([
            GraphAttentionLayer(in_features, self.head_dim, dropout)
            for _ in range(num_heads)
        ])
        
        self.linear = nn.Linear(out_features, out_features)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Node features, shape (num_nodes, in_features)
            edge_index: Edge connections, shape (2, num_edges)
        Returns:
            Multi-head aggregated node features, shape (num_nodes, out_features)
        """
        head_outputs = [head(x, edge_index) for head in self.heads]
        out = torch.cat(head_outputs, dim=1)
        out = self.linear(out)
        return out


class GCRMGraphModule(nn.Module):
    """
    Graph Cell Reasoning Module (GCRM) - stacked GAT layers for cell relationship modeling.
    """
    def __init__(self, input_dim: int = 519, hidden_dims: list = None, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [256, 128]
        
        self.layers = nn.ModuleList()
        
        # First layer
        self.layers.append(MultiHeadGATLayer(input_dim, hidden_dims[0], num_heads, dropout))
        
        # Hidden layers
        for i in range(len(hidden_dims) - 1):
            self.layers.append(MultiHeadGATLayer(hidden_dims[i], hidden_dims[i+1], num_heads, dropout))
        
        self.dropout = nn.Dropout(dropout)

    def forward(self, node_features: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """
        Args:
            node_features: (num_nodes, 519)
            edge_index: (2, num_edges)
        Returns:
            Refined node features (num_nodes, hidden_dims[-1])
        """
        x = node_features
        for layer in self.layers:
            x = layer(x, edge_index)
            x = F.relu(x)
            x = self.dropout(x)
        
        return x
