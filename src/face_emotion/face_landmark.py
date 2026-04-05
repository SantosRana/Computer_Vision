import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from PIL import Image
from pathlib import Path


# Initialize face landmarker
def create_face_landmarker(base_path, mode="image"):
    """ Create a MediaPipe FaceLandmarker for either image or video mode.""
    Args:
        base_path: Path of the model
        mode (str): "image" for static images, "video" for webcam/video stream. 
    Returns:
        vision.FaceLandmarker: Configured face landmarker instance.
    """
    if mode.lower() == "video":
        run_mode = vision.RunningMode.VIDEO
    else:
        run_mode = vision.RunningMode.IMAGE

    base_options = python.BaseOptions(model_asset_path=str(Path(base_path) / "face_landmarker.task"))
    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        running_mode=run_mode,
    )
    return vision.FaceLandmarker.create_from_options(options)
   

def extract_face_landmarks_image(image, landmarker):

    # Detect the landmarks
    result = landmarker.detect(image)
    
    if not result.face_landmarks:
        return None
    # Each face is itself a list of landmark objects (usually 468 for the full face mesh
    # result.face_landmarks is a list of faces detected in the image.
    #  Each lm is a MediaPipe Landmark object, not a simple list or array and  has attributes like .x, .y, .z (normalized).

    landmarks = [[lm.x, lm.y, lm.z] for lm in result.face_landmarks[0]]
    return np.array(landmarks)  # shape: (478, 3)

def extract_face_landmarks_video(image, landmarker, timestamp=0):
    # Detect the landmarks
    result = landmarker.detect_for_video(image, timestamp)
    
    if not result.face_landmarks:
        return None
    # Each face is itself a list of landmark objects (usually 468 for the full face mesh
    # result.face_landmarks is a list of faces detected in the image.
    #  Each lm is a MediaPipe Landmark object, not a simple list or array and  has attributes like .x, .y, .z (normalized).

    landmarks = [[lm.x, lm.y, lm.z] for lm in result.face_landmarks[0]]
    return np.array(landmarks)  # shape: (478, 3)