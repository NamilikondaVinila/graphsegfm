# GraphSegFM

**Graph-Based Confidence-Aware Multimodal Cell Segmentation Using Foundation Models**

This repository contains the official implementation of **GraphSegFM**, a framework designed to answer the core research question:
> *Can graph-based reasoning between neighboring cells improve the accuracy, reliability, and explainability of foundation-model-based cell segmentation?*

---

## 🚀 Key Features

* **GCRM (Graph Cell Reasoning Module):** Models spatial and semantic relationships between cell candidate masks using Graph Attention Networks (GAT).
* **LCPN (Learned Confidence Prediction Network):** Replaces heuristic weighting schemes with a learned, feature-rich confidence estimator combining morphologic, graph-context, and vision-language features.
* **Explainability Module:** Explains prediction confidence scores by analyzing local neighborhood statistics and morphology features.
* **Multimodal Integration:** Fuses BioMedCLIP semantic features and MedSAM/SAM2 visual segmentation candidates.
* **Multi-dataset support:** Built to run on MoNuSeg, TNBC, PanNuke, and Cell Tracking Challenge datasets.

---

## 📦 Repository Structure

```text
GraphSegFM/
│
├── configs/
│      └── config.yaml          # Hyperparameters and folder pathways
│
├── datasets/
│      └── cell_dataset.py      # Dataset loaders for MoNuSeg, TNBC, and CTC
│
├── preprocessing/
│      └── image_prep.py        # Microscopic image CLAHE & normalizations
│
├── segmentation/
│      ├── medsam.py            # MedSAM-style candidate generator
│      └── sam2.py              # SAM2 integration / fallback wrapper
│
├── morphology/
│      └── feature_extractor.py # Geometric and intensity-based features
│
├── clip/
│      └── biomed_clip.py       # BioMedCLIP node features
│
├── graph/
│      ├── graph_builder.py     # Cell spatial-graph builder
│      ├── gat.py               # Graph Attention Network layers
│      └── node_features.py     # Feature aggregation
│
├── confidence/
│      └── confidence_net.py    # Learned Confidence Prediction Network
│
├── explainability/
│      └── explainer.py         # Segmentation reasoning and visualizer
│
├── training/
│      └── engine.py            # Training/validation utilities
│
├── evaluation/
│      └── metrics.py           # Segmentation, execution, and calibration metrics
│
├── utils/
│      ├── logging_utils.py     # File & Console Logger
│      └── seed_utils.py        # Seed reproducibility managers
│
├── outputs/                    # Output checkpoints, logging reports
│
├── tests/
│      ├── test_base.py         # Pytest verification coverage
│      └── test_graph.py        # Graph, segmentation, and feature tests
│
├── requirements.txt            # Project dependencies
├── eval.py                     # Evaluation and visualization
└── train.py                    # Main pipeline orchestrator
```

---

## � Dataset support

Supported dataset names:
- `monuseg`
- `tnbc`
- `pannuke`
- `ctc`
- `mock`

Expected dataset folder layout:
```text
datasets/
├── monuseg/
│   ├── train/
│   │   ├── images/
│   │   └── masks/
│   └── val/
│       ├── images/
│       └── masks/
├── tnbc/
│   ├── train/
│   │   ├── images/
│   │   └── masks/
│   └── val/
│       ├── images/
│       └── masks/
├── pannuke/
│   ├── train/
│   │   ├── images/
│   │   └── masks/
│   └── val/
│       ├── images/
│       └── masks/
└── ctc/
    ├── train/
    │   ├── images/
    │   └── masks/
    └── val/
        ├── images/
        └── masks/
```

If your config `data_dir` points to the dataset root folder, the loader will automatically resolve the correct dataset subfolder based on `dataset_name`.

---
## 🧪 Running multi-dataset experiments

Once the actual datasets are placed under `datasets/<dataset_name>/`, use the experiment runner:

```bash
python run_experiments.py --data_root datasets --datasets monuseg tnbc pannuke ctc --output outputs/experiment_results.json
```

If a dataset directory is missing, add `--skip_missing` to continue with the remaining datasets.

---
## �🛠️ Installation & Setup

1. **Clone the Repository:**
   ```bash
   git clone https://github.com/your-username/GraphSegFM.git
   cd GraphSegFM
   ```

2. **Dependencies:**
   Create a virtual environment (e.g. conda) and install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

---

## 🏃 Running the Pipeline

To run the pipeline in demonstration/mock mode for Milestone 1 verification:
```bash
python train.py --config configs/config.yaml --mock_run
```

To run standard training or inference (once dataset paths are updated in `configs/config.yaml`):
```bash
python train.py --config configs/config.yaml
```

To run tests:
```bash
python -m pytest tests/
```
