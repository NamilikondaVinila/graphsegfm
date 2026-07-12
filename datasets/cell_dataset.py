import os
import glob
import numpy as np
import torch
from torch.utils.data import Dataset
import cv2

from preprocessing.image_prep import normalize_image, apply_clahe, resize_image_and_mask


class CellDataset(Dataset):
    """
    Dataset loader for MoNuSeg, TNBC, or custom datasets.
    Supports a mock mode for pipeline validation when no physical dataset is found.
    """
    def __init__(self, config: dict, split: str = "train", mock_mode: bool = False):
        self.config = config
        self.split = split
        self.mock_mode = mock_mode
        self.data_dir = config["data"]["data_dir"]
        self.image_size = tuple(config["data"]["image_size"])
        self.dataset_name = config["data"]["dataset_name"].lower()
        self.supported_datasets = {"monuseg", "tnbc", "pannuke", "ctc", "mock"}

        if self.dataset_name not in self.supported_datasets:
            print(f"WARNING: Unsupported dataset_name '{self.dataset_name}'; falling back to mock mode.")
            self.dataset_name = "mock"

        self.data_dir = self._resolve_dataset_root()

        # Preprocessing settings
        self.prep_config = config.get("preprocessing", {})
        self.should_normalize = self.prep_config.get("normalize", True)
        self.norm_type = self.prep_config.get("normalize_type", "min_max")
        self.should_clahe = self.prep_config.get("clahe", True)
        self.clahe_clip_limit = self.prep_config.get("clahe_clip_limit", 2.0)
        self.clahe_grid_size = tuple(self.prep_config.get("clahe_grid_size", [8, 8]))

        self.image_paths = []
        self.mask_paths = []

        if self.mock_mode:
            # Generate mock dataset metadata
            self.num_samples = 20 if split == "train" else 5
        else:
            self._discover_data()
            if len(self.image_paths) == 0:
                print(f"WARNING: No datasets found in data_dir: {self.data_dir}. Falling back to mock mode.")
                self.mock_mode = True
                self.num_samples = 20 if split == "train" else 5

    def _resolve_dataset_root(self) -> str:
        """
        Resolve the root dataset directory from the configured data_dir and dataset_name.
        Supports both explicit dataset paths and root folders containing dataset subdirectories.
        """
        if self.dataset_name == "mock":
            return self.data_dir

        normalized = os.path.normpath(self.data_dir)
        if os.path.basename(normalized).lower() == self.dataset_name:
            return normalized

        candidate = os.path.join(normalized, self.dataset_name)
        if os.path.exists(candidate) and os.path.isdir(candidate):
            return candidate

        if not os.path.exists(normalized):
            print(f"WARNING: Dataset root directory not found: {normalized}")

        return normalized

    def _discover_data(self):
        # Handle directory naming structures. Usually: data_dir/split/images and data_dir/split/masks
        split_dir = os.path.join(self.data_dir, self.split)
        images_dir = os.path.join(split_dir, "images")
        masks_dir = os.path.join(split_dir, "masks")

        if os.path.exists(images_dir) and os.path.exists(masks_dir):
            extensions = ("*.png", "*.tif", "*.tiff", "*.jpg", "*.jpeg")
            for ext in extensions:
                self.image_paths.extend(glob.glob(os.path.join(images_dir, ext)))
            
            # Sort to keep them aligned
            self.image_paths.sort()
            for img_path in self.image_paths:
                base_name = os.path.basename(img_path)
                mask_pattern = os.path.join(masks_dir, base_name)
                matched_masks = glob.glob(mask_pattern)
                if not matched_masks:
                    name_without_ext = os.path.splitext(base_name)[0]
                    matched_masks = glob.glob(os.path.join(masks_dir, f"{name_without_ext}*"))
                
                if matched_masks:
                    self.mask_paths.append(matched_masks[0])
                else:
                    self.image_paths.remove(img_path)
            
            print(f"Discovered {len(self.image_paths)} images and {len(self.mask_paths)} masks for split: {self.split}")
        else:
            # Fallback path if folder is structured flat: data_dir/images and data_dir/masks with a split logic
            images_root = os.path.join(self.data_dir, "images")
            masks_root = os.path.join(self.data_dir, "masks")
            if os.path.exists(images_root) and os.path.exists(masks_root):
                raw_images = []
                for ext in ("*.png", "*.tif", "*.tiff", "*.jpg", "*.jpeg"):
                    raw_images.extend(glob.glob(os.path.join(images_root, ext)))
                raw_images.sort()
                
                # Split indices: 80% train, 20% val
                np.random.seed(self.config["experiment"]["seed"])
                shuffled_indices = np.random.permutation(len(raw_images))
                split_idx = int(len(raw_images) * (1 - self.config["data"]["val_split"]))
                
                if self.split == "train":
                    selected_indices = shuffled_indices[:split_idx]
                else:
                    selected_indices = shuffled_indices[split_idx:]
                
                for idx in selected_indices:
                    img_path = raw_images[idx]
                    base_name = os.path.basename(img_path)
                    name_without_ext = os.path.splitext(base_name)[0]
                    matched = glob.glob(os.path.join(masks_root, f"{name_without_ext}*"))
                    if matched:
                        self.image_paths.append(img_path)
                        self.mask_paths.append(matched[0])
                
                print(f"Flat folder separation: Loaded {len(self.image_paths)} images for split: {self.split}")

    def _generate_mock_sample(self, index: int) -> tuple:
        """
        Creates a synthetic circular/blob cell image and its corresponding mask
        for testing and verification purposes.
        """
        h, w = 256, 256
        image = np.zeros((h, w, 3), dtype=np.uint8) + 30 # gray background
        mask = np.zeros((h, w), dtype=np.uint8)

        # Draw random cells (circles)
        rng = np.random.default_rng(index + (42 if self.split == "train" else 100))
        num_cells = rng.integers(10, 30)

        for cell_id in range(1, num_cells + 1):
            cy = rng.integers(20, h - 20)
            cx = rng.integers(20, w - 20)
            radius = rng.integers(8, 20)
            color_deviation = rng.integers(-10, 50, size=3)
            cell_color = np.clip(np.array([120, 90, 160]) + color_deviation, 0, 255).tolist()

            # Draw cell instance in image
            cv2.circle(image, (cx, cy), radius, cell_color, -1)
            # Add cell boundary border in image
            cv2.circle(image, (cx, cy), radius + 1, (20, 20, 20), 1)

            # Draw label in mask
            cv2.circle(mask, (cx, cy), radius, cell_id, -1)

        # Add noise
        noise = rng.normal(0, 15, (h, w, 3)).astype(np.int16)
        image = np.clip(image.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        return image, mask

    def __len__(self) -> int:
        if self.mock_mode:
            return self.num_samples
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> dict:
        if self.mock_mode:
            image, mask = self._generate_mock_sample(idx)
            img_path = f"mock_{self.split}_{idx}.png"
        else:
            img_path = self.image_paths[idx]
            image = cv2.imread(img_path)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            mask_path = self.mask_paths[idx]
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        # Apply CLAHE
        if self.should_clahe:
            image = apply_clahe(image, clip_limit=self.clahe_clip_limit, tile_grid_size=self.clahe_grid_size)

        # Normalization
        if self.should_normalize:
            image = normalize_image(image, norm_type=self.norm_type)
        else:
            image = image.astype(np.float32) / 255.0

        # Resize to standardized format
        image, mask = resize_image_and_mask(image, mask, self.image_size)

        # Convert to torch Tensors: Channel-first for PyTorch
        image_tensor = torch.from_numpy(image).permute(2, 0, 1).float()
        mask_tensor = torch.from_numpy(mask).unsqueeze(0).long()

        return {
            "image": image_tensor,
            "mask": mask_tensor,
            "image_path": img_path,
            "id": os.path.splitext(os.path.basename(img_path))[0]
        }
