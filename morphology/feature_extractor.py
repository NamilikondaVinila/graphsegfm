import numpy as np
from skimage.measure import regionprops


def extract_morphology_features(image: np.ndarray, label_mask: np.ndarray) -> dict:
    """
    Extracts geometric and intensity-based features for each candidate cell in the mask.
    Args:
        image: Preprocessed RGB or grayscale image, float32 or uint8, shape (H, W, 3) or (H, W).
        label_mask: Integer numpy array shape (H, W) where unique values (>0) represent cell targets.
    Returns:
        dict mapping cell_id -> 1D float32 numpy feature vector.
    """
    # Ensure image is in grayscale for intensity features
    if len(image.shape) == 3 and image.shape[2] == 3:
        gray_image = np.mean(image, axis=2)
    else:
        gray_image = image.squeeze()

    props = regionprops(label_mask, intensity_image=gray_image)
    features_dict = {}

    for prop in props:
        cell_id = prop.label
        
        # Compute shapes/aspect ratio features
        area = float(prop.area)
        perimeter = float(prop.perimeter)
        solidity = float(prop.solidity)
        eccentricity = float(prop.eccentricity)
        
        # Circularity formula: 4 * pi * Area / (Perimeter^2)
        if perimeter > 0:
            circularity = (4.0 * np.pi * area) / (perimeter ** 2)
        else:
            circularity = 0.0
            
        mean_intensity = float(prop.mean_intensity)
        
        # Standard deviation inside region
        region_pixels = prop.image_intensity[prop.image]
        std_intensity = float(np.std(region_pixels)) if len(region_pixels) > 0 else 0.0

        # Construct vector: [area, perimeter, solidity, eccentricity, circularity, mean_intensity, std_intensity]
        feature_vector = np.array([
            area,
            perimeter,
            solidity,
            eccentricity,
            circularity,
            mean_intensity,
            std_intensity
        ], dtype=np.float32)
        
        features_dict[cell_id] = feature_vector

    return features_dict
