import numpy as np
import cv2


class MedSAMSemiSupervisedCandidateGenerator:
    """
    Candidate cell segmentation generator using foundation models or standard
    microscopy watershed/thresholding algorithm fallbacks.
    Outputs a numpy label mask of shape (H, W) where each candidate cell has a unique integer ID.
    """
    def __init__(self, device: str = "cpu"):
        self.device = device

    def generate_candidates(self, image: np.ndarray) -> np.ndarray:
        """
        Generates individual cell mask candidates from an input image.
        Args:
            image: normalized/preprocessed float32 numpy array of shape (H, W, 3) or (H, W).
        Returns:
            Label mask of shape (H, W) with unique cell IDs (>0).
        """
        # Ensure image is in [0, 255] uint8 form
        if image.dtype != np.uint8:
            if np.max(image) <= 1.0:
                img_uint8 = (image * 255.0).astype(np.uint8)
            else:
                img_uint8 = np.clip(image, 0, 255).astype(np.uint8)
        else:
            img_uint8 = image.copy()

        # Convert to grayscale if it is RGB
        if len(img_uint8.shape) == 3 and img_uint8.shape[2] == 3:
            gray = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2GRAY)
        else:
            gray = img_uint8.squeeze()

        # Classical high-fidelity watershed fallback for cell boundary candidate detection:
        # 1. Otsu thresholding to find foreground
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # 2. Noise removal
        kernel = np.ones((3, 3), np.uint8)
        opening = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=2)
        
        # 3. Sure background area
        sure_bg = cv2.dilate(opening, kernel, iterations=3)
        
        # 4. Finding sure foreground area (Distance Transform)
        dist_transform = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
        _, sure_fg = cv2.threshold(dist_transform, 0.15 * dist_transform.max() if dist_transform.max() > 0 else 0.5, 255, 0)
        
        # 5. Finding unknown region
        sure_fg = np.uint8(sure_fg)
        unknown = cv2.subtract(sure_bg, sure_fg)
        
        # 6. Marker labelling
        _, markers = cv2.connectedComponents(sure_fg)
        
        # Add one to all labels so that sure background is not 0, but 1
        markers = markers + 1
        
        # Mark the unknown region with 0
        markers[unknown == 255] = 0
        
        # Apply watershed (Watershed requires 3 channel uint8 image)
        if len(img_uint8.shape) == 2 or img_uint8.shape[2] == 1:
            img_color = cv2.cvtColor(img_uint8, cv2.COLOR_GRAY2RGB)
        else:
            img_color = img_uint8
            
        markers = cv2.watershed(img_color, markers)
        
        # In OpenCV watershed, boundary lines are marked with -1. Reset background to 0
        # and represent candidates as positive IDs (>0)
        labels = np.zeros_like(markers)
        unique_labels = np.unique(markers)
        
        cell_id = 1
        for val in unique_labels:
            if val <= 1:  # -1 is boundary line, 1 is background marker
                continue
            labels[markers == val] = cell_id
            cell_id += 1

        return labels
