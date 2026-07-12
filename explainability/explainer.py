import numpy as np
import torch
import matplotlib.pyplot as plt


class SegmentationExplainer:
    """
    Explains segmentation confidence predictions by analyzing:
    - Local neighborhood statistics
    - Morphology feature contributions
    - Graph-based reasoning signals
    """
    def __init__(self):
        self.explanation_cache = {}

    def explain_confidence(self,
                          node_id: int,
                          node_features: np.ndarray,
                          morphology_features: np.ndarray,
                          neighbor_features: dict,
                          centroids: np.ndarray,
                          confidence_score: float) -> dict:
        """
        Generates explanation for a single cell's confidence score.
        Args:
            node_id: Cell identifier
            node_features: (519,) - full concatenated features
            morphology_features: (7,) - morphological properties
            neighbor_features: dict mapping neighbor_id -> features
            centroids: (num_nodes, 2) - cell centroids
            confidence_score: float in [0, 1]
        Returns:
            dict with explanation components
        """
        explanation = {
            "node_id": node_id,
            "confidence": confidence_score,
            "morphology_analysis": self._analyze_morphology(morphology_features),
            "neighborhood_analysis": self._analyze_neighborhood(neighbor_features),
            "spatial_analysis": self._analyze_spatial(node_id, centroids),
            "confidence_factors": []
        }
        
        # Determine main contributing factors
        if explanation["morphology_analysis"]["circularity"] > 0.8:
            explanation["confidence_factors"].append("Well-defined cell boundary (high circularity)")
        
        if explanation["neighborhood_analysis"]["neighbor_count"] > 3:
            explanation["confidence_factors"].append("Rich neighborhood context")
        
        if explanation["space_analysis"]["isolation_factor"] > 0.7:
            explanation["confidence_factors"].append("Clear spatial separation from neighbors")
        
        self.explanation_cache[node_id] = explanation
        return explanation

    def _analyze_morphology(self, morph_feat: np.ndarray) -> dict:
        """Analyzes morphological properties."""
        # Features: [area, perimeter, solidity, eccentricity, circularity, mean_intensity, std_intensity]
        return {
            "area": float(morph_feat[0]),
            "perimeter": float(morph_feat[1]),
            "solidity": float(morph_feat[2]),
            "eccentricity": float(morph_feat[3]),
            "circularity": float(morph_feat[4]),
            "mean_intensity": float(morph_feat[5]),
            "std_intensity": float(morph_feat[6]),
            "assessment": "Regular cell" if float(morph_feat[2]) > 0.8 else "Irregular shape"
        }

    def _analyze_neighborhood(self, neighbor_features: dict) -> dict:
        """Analyzes local neighborhood properties."""
        num_neighbors = len(neighbor_features)
        avg_sim = np.mean([f.get("similarity", 0.5) for f in neighbor_features.values()]) if num_neighbors > 0 else 0.0
        
        return {
            "neighbor_count": num_neighbors,
            "avg_similarity": float(avg_sim),
            "assessment": f"{num_neighbors} neighbors detected"
        }

    def _analyze_spatial(self, node_id: int, centroids: np.ndarray) -> dict:
        """Analyzes spatial relationships."""
        if len(centroids) > 1:
            distances = np.linalg.norm(centroids - centroids[node_id], axis=1)
            distances = distances[distances > 0]  # Exclude self
            
            isolation_factor = float(np.min(distances) / (np.mean(distances) + 1e-6)) if len(distances) > 0 else 0
        else:
            isolation_factor = 1.0
        
        return {
            "isolation_factor": isolation_factor,
            "assessment": "Well-separated" if isolation_factor > 0.7 else "Clustered region"
        }
    
    def space_analysis(self, node_id: int, centroids: np.ndarray) -> dict:
        """Alias for _analyze_spatial for consistent naming."""
        return self._analyze_spatial(node_id, centroids)

    def visualize_explanation(self, node_id: int, save_path: str = None):
        """
        Creates a visualization of prediction explanation.
        """
        if node_id not in self.explanation_cache:
            print(f"No cached explanation for node {node_id}")
            return
        
        exp = self.explanation_cache[node_id]
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        fig.suptitle(f"Explanation for Cell {node_id} (Confidence: {exp['confidence']:.3f})")
        
        # Morphology breakdown
        morph = exp["morphology_analysis"]
        morph_keys = [k for k in morph.keys() if k != "assessment"]
        morph_vals = [morph[k] for k in morph_keys]
        axes[0, 0].bar(range(len(morph_vals)), morph_vals)
        axes[0, 0].set_xticks(range(len(morph_keys)))
        axes[0, 0].set_xticklabels(morph_keys, rotation=45, ha='right')
        axes[0, 0].set_title("Morphology Features")
        axes[0, 0].set_ylabel("Normalized Value")
        
        # Neighborhood info
        neigh = exp["neighborhood_analysis"]
        neighbor_info = f"Count: {neigh['neighbor_count']}\nAvg Sim: {neigh['avg_similarity']:.3f}"
        axes[0, 1].text(0.5, 0.5, neighbor_info, ha='center', va='center', fontsize=12)
        axes[0, 1].set_title("Neighborhood Analysis")
        axes[0, 1].axis('off')
        
        # Spatial info
        spatial = exp["spatial_analysis"]
        spatial_info = f"Isolation: {spatial['isolation_factor']:.3f}\n{spatial['assessment']}"
        axes[1, 0].text(0.5, 0.5, spatial_info, ha='center', va='center', fontsize=12)
        axes[1, 0].set_title("Spatial Analysis")
        axes[1, 0].axis('off')
        
        # Confidence factors
        factors_text = "\n".join(exp["confidence_factors"]) if exp["confidence_factors"] else "No major factors"
        axes[1, 1].text(0.5, 0.5, factors_text, ha='center', va='center', fontsize=11, wrap=True)
        axes[1, 1].set_title("Contributing Factors")
        axes[1, 1].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Explanation saved to {save_path}")
        
        plt.close()

    def generate_report(self, explanations: list, save_path: str = None) -> str:
        """
        Generates a summary report from multiple explanations.
        """
        report = "=== Segmentation Explanation Report ===\n\n"
        
        for exp in explanations:
            report += f"Cell {exp['node_id']}: Confidence = {exp['confidence']:.3f}\n"
            report += f"  - {exp['morphology_analysis']['assessment']}\n"
            report += f"  - {exp['neighborhood_analysis']['assessment']}\n"
            report += f"  - {exp['spatial_analysis']['assessment']}\n\n"
        
        if save_path:
            with open(save_path, 'w') as f:
                f.write(report)
            print(f"Report saved to {save_path}")
        
        return report
