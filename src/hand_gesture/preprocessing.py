import torch
import numpy as np
import cv2
import mediapipe as mp
from PIL import Image
from hand_gesture.hand_landmark import *  # Hand Landmarks Extraction Function

# Extract landmarks using Mediapipe and Normalize them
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
    landmarks, handedness = extractor(mp_image)  # hand landmark extraction function

    if landmarks is None:
        return None, None

    return landmarks, handedness


def process_and_normalize_landmarks(landmarks, max_missing=5):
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

    # Anchor at wrist (index 0)
    anchor = node_features[0]
    node_features = node_features - anchor

    max_dist = torch.norm(node_features, dim=1).max()
    if max_dist > 0:
        node_features = node_features / max_dist

    return node_features.flatten()

