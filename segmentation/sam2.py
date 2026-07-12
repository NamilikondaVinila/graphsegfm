import numpy as np
import cv2


class SAM2CandidateGenerator:
    """
    SAM2 integration wrapper for segmentation candidate generation.
    In this baseline repository, this class provides a lightweight fallback
    implementation and a consistent API for future SAM2 model binding.
    """
    def __init__(self, device: str = "cpu", model_name: str = "sam_v2"):
        self.device = device
        self.model_name = model_name

    def generate_candidates(self, image: np.ndarray) -> np.ndarray:
        """
        Generates candidate masks for the input image.
        Args:
            image: Input image array, either uint8 or float32 with shape (H, W, 3).
        Returns:
            Label mask of shape (H, W) containing unique candidate IDs.
        """
        if image.dtype != np.uint8:
            if np.max(image) <= 1.0:
                img_uint8 = (image * 255.0).astype(np.uint8)
            else:
                img_uint8 = np.clip(image, 0, 255).astype(np.uint8)
        else:
            img_uint8 = image.copy()

        # Convert to grayscale for watershed fallback
        if img_uint8.ndim == 3 and img_uint8.shape[2] == 3:
            gray = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2GRAY)
        else:
            gray = img_uint8

        # Use Otsu thresholding plus connected components as a simple SAM2 fallback.
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        kernel = np.ones((5, 5), np.uint8)
        opening = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=2)

        # Distance transform to separate regions
        dist_transform = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
        _, sure_fg = cv2.threshold(dist_transform, 0.2 * dist_transform.max(), 255, 0)
        sure_fg = np.uint8(sure_fg)
        sure_bg = cv2.dilate(opening, kernel, iterations=3)
        unknown = cv2.subtract(sure_bg, sure_fg)

        _, markers = cv2.connectedComponents(sure_fg)
        markers = markers + 1
        markers[unknown == 255] = 0

        color_img = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB) if gray.ndim == 2 else img_uint8
        markers = cv2.watershed(color_img, markers)

        labels = np.zeros_like(markers, dtype=np.int32)
        cell_id = 1
        for label in np.unique(markers):
            if label <= 1:
                continue
            labels[markers == label] = cell_id
            cell_id += 1

        return labels
