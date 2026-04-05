import torch
import numpy as np
import cv2
import mediapipe as mp
from PIL import Image
from face_emotion.face_landmark import *  # Face Landmarks Extraction Function

def extract_landmarks(img_path, extractor):
    """
    Load image and extract raw landmarks.

    Args:
        img_path (str): Path to image file/ Image
        extractor (callable): Mediapipe landmark extractor function.
        transform (callable, optional): Torchvision transform.

    Returns:
        np.ndarray or None: Raw landmarks [N, 3] or None if extraction fails.
    """
    if isinstance(img_path, str):
        img = cv2.imread(img_path)
        if img is None:
            raise ValueError(f"Could not read image at {img_path}")
    else:
        # Assume it's already a frame (numpy array)
        img = img_path
        
    # Converts the image from BGR → RGB for Mediapipe
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

     # Wrap into MediaPipe Image with explicit sRGB format
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
    
    # Extract landmarks
    landmarks = extractor(mp_image)
    if landmarks is None:
        return None

    return landmarks


def process_and_normalize_landmarks(landmarks, max_missing=50):
    """ Process raw landmarks into normalized node features.
    Args:
        landmarks (np.ndarray): Raw landmarks of shape [N, 3].
        max_missing (int): Maximum allowed missing landmarks.
    Returns:
        torch.Tensor or None: Normalized node features [N, 3] or None if too many missing.
    """ 
    # Convert to tensor
    node_features = torch.tensor(landmarks, dtype=torch.float32)

    # Missing landmarks
    missing_mask = (node_features == 0).all(dim=1)
    if missing_mask.sum().item() > max_missing:
        return None

    valid = node_features[~missing_mask]

    # Center: face centroid
    center = valid.mean(dim=0)
    node_features = node_features - center

    # Scale: RMS face size for pose invariance.
    scale = torch.sqrt(
        torch.mean(torch.sum((valid - center) ** 2, dim=1))
    )
    if scale > 0:
        node_features = node_features / scale
        
    # Replace missing landmarks with 0 (center after normalization)
    node_features[missing_mask] = 0.0
    
    return node_features
