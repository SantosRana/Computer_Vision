# Real-Time Multimodal Emotion and Hand Gesture Recognition

A real-time computer vision system that performs:
- Face Emotion Recognition using Graph Convolutional Networks (GCN)
- Hand Gesture Recognition using a Landmark-based MLP classifier
- Integrated multimodal inference from a single webcam stream

The system is built using MediaPipe, PyTorch, and OpenCV.

## Project Overview
This project implements a modular real-time vision pipeline that:
- Extracts facial and hand landmarks using MediaPipe
- Applies preprocessing (normalization and landmarks augmentation)
- Performs hand gesture classification using an MLP model
- Detects waving
- Performs emotion classification using a GCN model
- Displays combined predictions on a live webcam feed
- Draw landmarks and Connections

The architecture is designed to be modular, scalable, and real-time efficient.

## Features
- Real-time webcam inference
- Landmark-based preprocessing and visualization
- GCN-based facial emotion recognition
- MLP-based hand gesture classification
- Integrated multimodal output


## System Architecture
The system follows a structured pipeline:

```
          Webcam Frame
               ↓
          MediaPipe Landmark Extraction
               ↓
Preprocessing (Normalization, Augmentations) 
     ↓                    ↓
Face GCN Model      Hand MLP Model
     ↓                    ↓
Emotion Output      Gesture Output
     ↓
Multimodal Display Overlay

```

Both models operate on the same video frame for efficient real-time processing.


## Folder Structure

``` 
computer_vision_project/
│
├── data/                          # Datasets, test images and problem images
│   ├── external_test_images/      # Custom images for external emotion testing
│   └── hand_gesture_problem/      # Images demonstrating gesture edge cases
│
├── demo/                          # Demo videos for project evaluation(linked below)
│   ├── face_demo.mp4              # Face emotion recognition demo
│   ├── hand_gesture.mp4           # Hand gesture recognition demo
│   └── integrated.mp4             # Combined multimodal demo
│
├── docs/                          # Project documentation
│   ├── Computer_Vision_GCN_MLP_Tech_Report.md   # Technical report
│   └── dataset_modification_log.md              # Dataset preprocessing notes
│
├── features/                      # Pre-extracted landmark features (.pt tensors)
│   ├── affectnet_train.pt
│   ├── affectnet_val.pt
│   ├── affectnet_test.pt
│   ├── hagrid_train.pt
│   └── hagrid_test.pt
│
├── notebooks/                     # Complete pipeline implementaion, visualization and analysis
│   ├── face_emotion.ipynb         
│   └── hand_gesture.ipynb
│
├── results/                       # Saved evaluation outputs
│   ├── face_emotion_results.pkl
│   └── hand_gesture_results.pkl
│
├── src/                           # Source code (modular implementation)
│   ├── face_emotion/              # Face emotion recognition module (GCN-based)
│   │   ├── connection.py          # Facial landmark graph connections
│   │   ├── dataset_split.py       # Train/val/test splitting logic
│   │   ├── draw_face.py           # Landmark visualization utilities
│   │   ├── eval_and_visualize.py  # Evaluation & confusion matrix plotting
│   │   ├── face_landmark.py       # MediaPipe face landmark extraction
│   │   ├── graph_dataset.py       # PyTorch Geometric dataset class with feature expression and augmentation
│   │   ├── inference.py           # Model inference pipeline
│   │   ├── model_architecture.py  # GCN architecture
│   │   ├── preprocessing.py       # Data preprocessing pipeline
│   │   ├── train_gcn.py           # GCN training script
│   │   └── __init__.py
│   │
│   ├── hand_gesture/              # Hand gesture recognition module (MLP-based)
│   │   ├── draw_hand.py           # Hand landmark visualization
│   │   ├── eval_and_visualize.py  # Evaluation utilities
│   │   ├── hand_landmark.py       # MediaPipe hand landmark extraction
│   │   ├── model_architecture.py  # MLP architecture definition
│   │   ├── preprocessing.py       # Feature preprocessing
│   │   ├── train_mlp.py           # MLP training script
│   │   ├── waving.py              # Wave detection
│   │   └── __init__.py
│   │
│   └── scripts/                   # Utility scripts
│       ├── dataset_download.py    # Kaggle dataset download script
│       └── landmark_model.py      # MediaPipe task model handling
│
├── weights/                       # Pretrained models & MediaPipe task models(not uploaded)
│   ├── emotion_gcn_model.pth
│   ├── hand_gesture_model.pth
│   ├── face_landmarker.task
│   └── hand_landmarker.task
│
├── .gitignore                     # Ignored files (env, cache, credentials)
├── main_face_emotion.py           # Entry point for face emotion system
├── main_hand_gesture.py           # Entry point for hand gesture system
├── main_multimodel.py             # Integrated multimodal system
├── README.md                      # Project overview & setup instructions
└── requirements.txt               # Project dependencies

 ```

# Models
## 1 Face Emotion Model

- Input: Preprocessed facial landmarks 
- Architecture: Graph Convolutional Network (GCN)
- Parameters: 109,713
- Output: Emotion class prediction

Preprocessing:
- Scale Normalization
- Landmark Augmentations
- Feature Expressions

Emotion classes:
Happy, Sad, Anger, Surprise, Neutral, Disgust, Fear

## 2 Hand Gesture Model

- Input: 21 hand landmarks (x, y, z)
- Input size: 63 (21 landmarks × 3 coordinates)
- Architecture: Multi-Layer Perceptron (MLP)
- Parameters: 19,405
- Output: 13 gesture classes and Wave detection

Preprocessing:
- Relative to wrist
- Distance normalization

Gesture classes:
Palm, Fist, Peace, Ok, One, Rock, Like, Call, Three, Four, Mute, Stop, Dislike

# Installation
## 1 Requirements

- Python 3.8+
- Webcam
- Jupyter Notebook (for running .ipynb files)
- Dependencies listed in requirements.txt


# 2 Install Dependencies
``` pip install -r requirements.txt ```

# 3 Running the Application
``` python main_multimodel.py ```    # Integrated Multimodal

``` python main_face_emotion.py ```  # Face Emotion Recognition

``` python main_hand_gesture.py ```  # Hand Gesture Recognition


Make sure:
- Model weights are placed in weights/ folder
- Webcam is connected and accessible
- face_landmarker.task and hand_landmarker.task models are downloaded and placed in models/ folder

# Dataset Download Instructions
## Option 1 — Download Automatically Using Kaggle API
- Install Kaggle
- Get Kaggle API Token (Download kaggle.json)
- Create a folder named .kaggle inside your user directory
- Move kaggle.json into that folder

## Option 2 - Manually download the dataset from Kaggle or another public source.
- After downloading, Extract the dataset and place it inside data.



# Performance Considerations

- Single-threaded real-time pipeline
- Shared frame for both face and hand inference
- Landmark extraction is the main computational bottleneck
- Designed for real-time performance on CPU


# Future Improvements
- Extend the current hand gesture recognition system to a sign language recognition framework
- Add body pose recognition
- Improve emotion dataset quality
- Fine tune on webcam datasets
- Deploy as web application

## 🎥 Demo

A recorded demonstration of the system functionalities:

- Hand Gesture Recognition: [View Demo](https://drive.google.com/file/d/1Hjbce3CY3ubegjlWDY60J-O9Fa5Vy0wA/preview)
- Face Emotion Recognition: [View Demo](https://drive.google.com/file/d/1bBYPMHlu-3YLehGb9MS0g39KBspzGnB5/preview)
- Multimodal System: [View Demo](https://drive.google.com/file/d/1tJdIH-h3oPx7r9wL-_67zk1ctv_zsfEe/preview)

**Note: Full implementation of project pipeline from data download to evaluation and visualization is shown in the notebooks.**  
## Pretrained Models

Due to file size limitations, pretrained model weights are not included in this repository.

You can download them here:
[Download models here](https://drive.google.com/drive/folders/1lULLSJGfLq1lm9pTalN15bXDk4zGl2Z4?preview)

After downloading, place them in the `weights/` folder.
