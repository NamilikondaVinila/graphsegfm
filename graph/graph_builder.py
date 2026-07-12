import numpy as np
import torch
from scipy.spatial import distance_matrix
from skimage.measure import regionprops

from morphology.feature_extractor import extract_morphology_features
from clip.biomed_clip import BioMedCLIPFeatureExtractor


def build_cell_graph(image: np.ndarray, label_mask: np.ndarray, k: int = 5) -> dict:
    """
    Builds a cell spatial graph from candidates.
    Args:
        image: Preprocessed input image, shape (H, W, 3) or (H, W).
        label_mask: Label mask where unique values > 0 are cell candidates.
        k: Number of nearest neighbors to connect for each cell.
    Returns:
        dict containing:
            'x': Node feature tensor of shape (num_nodes, 519)
            'edge_index': Edge connection tensor of shape (2, num_edges)
            'centroids': Centroids array of shape (num_nodes, 2)
            'node_ids': List of original cell IDs
    """
    # Find all region properties
    props = regionprops(label_mask)
    num_nodes = len(props)
    
    if num_nodes == 0:
        return {
            "x": torch.zeros((0, 519), dtype=torch.float32),
            "edge_index": torch.zeros((2, 0), dtype=torch.long),
            "centroids": np.zeros((0, 2), dtype=np.float32),
            "node_ids": []
        }

    # Extract morphology and CLIP extractors
    morph_features_dict = extract_morphology_features(image, label_mask)
    clip_extractor = BioMedCLIPFeatureExtractor(embed_dim=512)

    node_features = []
    centroids = []
    node_ids = []

    for prop in props:
        cell_id = prop.label
        node_ids.append(cell_id)
        
        # Centroid (y, x)
        cy, cx = prop.centroid
        centroids.append([cx, cy])  # Use (x, y) coordinates for distance

        # Get morphological features (dim=7)
        morph_vec = morph_features_dict.get(cell_id, np.zeros(7, dtype=np.float32))

        # Get CLIP features (dim=512)
        bbox = prop.bbox  # (ymin, xmin, ymax, xmax)
        clip_vec = clip_extractor.extract_patch_embedding(image, bbox)

        # Concatenate: 519-d vector
        full_feat = np.concatenate([morph_vec, clip_vec], axis=0)
        node_features.append(full_feat)

    # Convert to arrays and tensors
    node_features = np.stack(node_features, axis=0) # shape (num_nodes, 519)
    centroids = np.array(centroids, dtype=np.float32) # shape (num_nodes, 2)

    x_tensor = torch.from_numpy(node_features).float()

    # Build k-NN edges
    edge_sources = []
    edge_targets = []

    if num_nodes > 1:
        # Distance matrix
        dist_mat = distance_matrix(centroids, centroids)
        
        # For each node, find k-nearest neighbors (excluding itself)
        neighbors_count = min(k, num_nodes - 1)
        
        for i in range(num_nodes):
            nearest_indices = np.argsort(dist_mat[i])
            # Exclude index i itself (which resides at idx 0)
            for neighbor_idx in nearest_indices[1 : 1 + neighbors_count]:
                edge_sources.append(i)
                edge_targets.append(neighbor_idx)

    edge_index_tensor = torch.tensor([edge_sources, edge_targets], dtype=torch.long)

    return {
        "x": x_tensor,
        "edge_index": edge_index_tensor,
        "centroids": centroids,
        "node_ids": node_ids
    }
