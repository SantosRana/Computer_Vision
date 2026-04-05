import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from pathlib import Path


def create_hand_landmarker(base_path, mode="image"):
    """
    Create a MediaPipe HandLandmarker for either image or video mode.

    Args:
        base_path: Path of the model
        mode (str): "image" for static images, "video" for webcam/video stream.

    Returns:
        vision.HandLandmarker: Configured hand landmarker instance.
    """
    base_options = python.BaseOptions(model_asset_path=str(Path(base_path) / "hand_landmarker.task"))
    # Choose running mode based on argument
    if mode.lower() == "video":
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            num_hands=2,
            running_mode=vision.RunningMode.VIDEO
        )
    elif mode.lower() == "image":
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            num_hands=2,
            running_mode=vision.RunningMode.IMAGE
        )
    else:
        raise ValueError("Unsupported mode")

    return vision.HandLandmarker.create_from_options(options)


def extract_hand_landmarks_image(image, landmarker):
    """
    Extract hand landmarks from an image using MediaPipe HandLandmarker.

    Args:
        image (np.ndarray): Input frame (BGR from OpenCV).
        landmarker (vision.HandLandmarker): The MediaPipe hand landmarker instance.
        
    Returns:
        np.ndarray or None: Flattened landmark vector (63 values) or None if no hand detected.
    """
    
    # Detect the landmarks
    result = landmarker.detect(image)

    if not result.hand_landmarks:
        return None, None
    
    # Find the hand with the smallest average y (highest in the image)
    top_hand = None
    min_avg_y = float("inf")
    
    # Extract the  top hand making gesture
    for idx, hand_landmarks in enumerate(result.hand_landmarks):
        avg_y = np.mean([lm.y for lm in hand_landmarks])
        if avg_y < min_avg_y:
            min_avg_y = avg_y
            top_hand = hand_landmarks
            top_idx = idx

    landmarks = np.array([[lm.x, lm.y, lm.z] for lm in top_hand])

    # Align handedness with selected hand
    # handedness is a list of lists of Classifications; take the top category
    handedness = result.handedness[top_idx][0].category_name  # "Left" or "Right" 
    
    return np.array(landmarks), handedness

def extract_hand_landmarks_video(image, landmarker, timestamp=0):
    """
    Extract hand landmarks from a video frame using MediaPipe HandLandmarker.

    Args:
        image (np.ndarray): Input frame (BGR from OpenCV).
        landmarker (vision.HandLandmarker): The MediaPipe hand landmarker instance.
        timestamp (int): Timestamp in milliseconds for video frames.
        
    Returns:
        np.ndarray or None: Flattened landmark vector (63 values) or None if no hand detected.
    """
    # Detect the landmarks
    result = landmarker.detect_for_video(image, timestamp)

    if not result.hand_landmarks:
        return None, None
    
    # Find the hand with the smallest average y (highest in the image)
    top_hand = None
    min_avg_y = float("inf")
    
    # Extract the  top hand making gesture
    for idx, hand_landmarks in enumerate(result.hand_landmarks):
        avg_y = np.mean([lm.y for lm in hand_landmarks])
        if avg_y < min_avg_y:
            min_avg_y = avg_y
            top_hand = hand_landmarks
            top_idx = idx

    # Convert landmarks into a flat vector
    landmarks = []
    for lm in top_hand:
        landmarks.extend([lm.x, lm.y, lm.z])
      
    
    # Align handedness with selected hand
    # handedness is a list of lists of Classifications; take the top category
    handedness = result.handedness[top_idx][0].category_name  # "Left" or "Right" 
    
    return np.array(landmarks), handedness



   

