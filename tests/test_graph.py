import numpy as np
import torch
import cv2

from segmentation.medsam import MedSAMSemiSupervisedCandidateGenerator
from morphology.feature_extractor import extract_morphology_features
from clip.biomed_clip import BioMedCLIPFeatureExtractor
from graph.graph_builder import build_cell_graph


def test_medsam_candidate_generator():
    # Make a synthetic image with 3 white circles (representing cells)
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    cv2.circle(image, (25, 25), 10, (255, 255, 255), -1)
    cv2.circle(image, (75, 25), 8, (255, 255, 255), -1)
    cv2.circle(image, (50, 75), 12, (255, 255, 255), -1)

    generator = MedSAMSemiSupervisedCandidateGenerator()
    label_mask = generator.generate_candidates(image)

    assert label_mask.shape == (100, 100)
    unique_ids = np.unique(label_mask)
    assert len(unique_ids) > 1
    assert 0 in unique_ids


def test_morphology_feature_extractor():
    image = np.ones((50, 50, 3), dtype=np.uint8) * 100
    label_mask = np.zeros((50, 50), dtype=np.int32)
    label_mask[5:15, 5:15] = 1
    label_mask[30:40, 30:40] = 2

    features = extract_morphology_features(image, label_mask)
    assert 1 in features
    assert 2 in features
    
    feat_dim = features[1].shape[0]
    assert feat_dim == 7


def test_clip_feature_extractor():
    image = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
    extractor = BioMedCLIPFeatureExtractor(embed_dim=512)
    
    bbox = (10, 10, 30, 30)
    embedding = extractor.extract_patch_embedding(image, bbox)
    
    assert embedding.shape == (512,)
    assert np.isclose(np.linalg.norm(embedding), 1.0, atol=1e-5)


def test_build_cell_graph():
    image = np.ones((100, 100, 3), dtype=np.uint8) * 128
    label_mask = np.zeros((100, 100), dtype=np.int32)
    
    label_mask[10:20, 10:20] = 1
    label_mask[40:50, 40:50] = 2
    label_mask[70:80, 70:80] = 3

    graph = build_cell_graph(image, label_mask, k=2)

    assert "x" in graph
    assert "edge_index" in graph
    assert "centroids" in graph
    assert "node_ids" in graph

    assert graph["x"].shape == (3, 519)
    assert len(graph["node_ids"]) == 3
    assert graph["centroids"].shape == (3, 2)
    assert graph["edge_index"].shape == (2, 6)
