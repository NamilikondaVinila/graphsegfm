import cv2
import numpy as np


def normalize_image(image: np.ndarray, norm_type: str = "min_max") -> np.ndarray:
    """
    Normalizes a numpy image.
    Args:
        image: Numpy array of shape (H, W) or (H, W, C).
        norm_type: 'min_max' (scales to [0, 1]) or 'z_score' (zero mean, unit variance).
    Returns:
        Normalized float32 numpy array.
    """
    img_float = image.astype(np.float32)
    if norm_type == "min_max":
        min_val = np.min(img_float)
        max_val = np.max(img_float)
        if max_val - min_val > 0:
            return (img_float - min_val) / (max_val - min_val)
        else:
            return np.zeros_like(img_float)
    elif norm_type == "z_score":
        mean = np.mean(img_float)
        std = np.std(img_float)
        if std > 0:
            return (img_float - mean) / std
        else:
            return img_float - mean
    else:
        raise ValueError(f"Unknown norm_type: {norm_type}")


def apply_clahe(image: np.ndarray, clip_limit: float = 2.0, tile_grid_size: tuple = (8, 8)) -> np.ndarray:
    """
    Applies CLAHE (Contrast Limited Adaptive Histogram Equalization) to 2D image.
    If image is RGB, converts to LAB, applies CLAHE to L channel, and converts back.
    Args:
        image: Numpy array of shape (H, W) or (H, W, 3).
        clip_limit: Threshold for contrast limiting.
        tile_grid_size: Size of grid for histogram equalization.
    Returns:
        CLAHE enhanced image.
    """
    # Check data type and convert to uint8 if needed
    if image.dtype != np.uint8:
        # Scale to [0, 255] if float
        if np.max(image) <= 1.0:
            img_uint8 = (image * 255.0).astype(np.uint8)
        else:
            img_uint8 = np.clip(image, 0, 255).astype(np.uint8)
    else:
        img_uint8 = image.copy()

    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)

    if len(img_uint8.shape) == 3 and img_uint8.shape[2] == 3:
        # RGB image
        lab = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab)
        cl = clahe.apply(l_channel)
        merged = cv2.merge((cl, a_channel, b_channel))
        enhanced = cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)
    else:
        # Grayscale image
        # If shape is channel-last, remove dimensions for CLAHE
        if len(img_uint8.shape) == 3 and img_uint8.shape[2] == 1:
            enhanced = clahe.apply(img_uint8[:, :, 0])
            enhanced = np.expand_dims(enhanced, axis=-1)
        else:
            enhanced = clahe.apply(img_uint8)

    # Return original dtype scaled format
    if image.dtype != np.uint8:
        return enhanced.astype(np.float32) / 255.0
    return enhanced


def resize_image_and_mask(image: np.ndarray, mask: np.ndarray, target_size: tuple) -> tuple:
    """
    Resizes image and mask to the target size.
    Uses bilinear interpolation for the image and nearest neighbor for the mask.
    Args:
        image: Numpy array of shape (H, W) or (H, W, C).
        mask: Numpy array of shape (H, W) or (H, W, 1).
        target_size: Tuple containing (target_height, target_width).
    Returns:
        Tuple of (resized_image, resized_mask).
    """
    h_target, w_target = target_size
    resized_img = cv2.resize(image, (w_target, h_target), interpolation=cv2.INTER_LINEAR)
    # OpenCV resize requires 2D shape or preserves channel
    resized_mask = cv2.resize(mask, (w_target, h_target), interpolation=cv2.INTER_NEAREST)
    return resized_img, resized_mask
