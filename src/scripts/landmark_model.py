
import os
import wget

def download_mediapipe_models(models_dir, model_name):
    """
    Download MediaPipe .task model files for face and hand landmarks.
    
    Args:
        models_dir (str): Directory where models will be saved.
        model_name (str): Name of the model
    """
    os.makedirs(models_dir, exist_ok=True)

    model_urls = {
        "face_landmarker.task": "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
        "hand_landmarker.task": "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
    }

    for filename, url in model_urls.items():
        if filename == model_name:
            save_path = os.path.join(models_dir, filename)
            if not os.path.exists(save_path):
                print(f"Downloading {filename}...")
                wget.download(url, save_path)
            else:
                print(f"✓ {filename} already exists")

    
    # Final check
    print("\nDownloaded files:")
    for filename in model_urls.keys():
        path = os.path.join(models_dir, filename)
        if os.path.exists(path):
            print(f"✓ {path} exists")
        else:
            print(f"✗ {path} is missing")