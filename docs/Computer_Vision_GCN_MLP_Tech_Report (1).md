---
title: Technical Report
---

Real-Time Hand Gesture Recognition (MLP) and Facial Emotion Recognition
(GCN)

# Abstract

This report presents the development of two individual real-time computer vision systems and their integration into a unified multimodal system. 
- Hand Gesture Recognition using a Multi-Layer Perceptron (MLP) 
- Facial Emotion Recognition using a Graph Convolutional Network (GCN)
- Integrated Real Time Multimodal System 

The systems rely on MediaPipe-based landmark extraction and structured geometric learning instead of raw image-based CNNs. For facial emotion recognition, a Graph Convolutional Network is employed to capture spatial relationships between facial landmarks. For hand gesture recognition, a normalized landmark vector is processed using a lightweight MLP classifier.

The work focuses on preprocessing strategies, landmarks extraction and normalization, visualizations, structured data modeling, training methodology and evaluation. The systems  perform real-time inference using webcam.
Experimental evaluation demonstrates stable real-time performance, lightweight model size, and effective prediction  highlighting the practicality of landmark-based learning as a computationally efficient alternative to image-based deep learning systems.


# 1. Introduction

Traditional computer vision systems rely on convolutional neural networks (CNNs) .
While CNNs based approach gives high accuracy , they often require large datasets, heavy computations, and complex training pipelines. Also, they can be sensitive to lighting, scale and position.

Instead of using convolutional neural networks directly on images, this project explores alternative approach: landmark-based learning.  Facial and hand keypoints extracted using Mediapipe are treated as structured geometric data rather than raw pixel grids.
By focusing on landmarks, the system enables lightweight and faster real time inference.

The core idea behind this work is that behaviors such as facial emotions and hand gestures can be represented through coordinates. For example, Hand gestures can be identified through finger configurations and wrist positions. Likewise, Face emotion can be characterized by relative movements of eyebrows, eyes, and mouth landmarks.
This geometric representation enables the use of structured learning methods:
•	A Multi-Layer Perceptron (MLP) for static hand gesture classification.
•	A Graph Convolutional Network (GCN) for facial emotion recognition, where landmarks are modeled as nodes connected by anatomical relationships.
•	A real-time multimodal system that integrates predictions from both modalities.

The objective of this project was to design efficient, lightweight systems capable of real-time webcam inference while maintaining robustness and interpretability.

# 2. Methodology

## 2.1. Hand Gesture Recognition System

### 2.1.1 System Overview
The Hand Gesture Recognition module is designed to classify hand gestures using geometric landmark  extracted through MediaPipe’s Hand Landmarker model. Instead of processing raw images, the system operates on landmark coordinates, which reduces computation. 

### 2.1.2 Processing Pipeline 
The system uses the HaGRID dataset, which provides a large collection of labeled hand gesture images.  MediaPipe’s Hand Landmarker is used to extract 21 three-dimensional landmarks from the images. The landmarks are then normalized and flattened to feed into the Multi-Layer Perceptron classifier to produce result. The pipeline is as follows:

```HaGRID Dataset → Landmark Extraction → Normalization → Normalized Dataset → DataLoader → MLP Classifier → Gesture Prediction```

### 2.1.3 Network Architecture
The hand gesture recognition module uses a lightweight Multi-Layer Perceptron (MLP) operating on 63-dimensional input features derived from 21 hand landmarks (x, y, z coordinates).
The network consists of three fully connected hidden layers with progressively decreasing dimensionality (128, 64, and 32 units), each followed by batch normalization, ReLU activation, and dropout regularization (p = 0.5). The final output layer maps the learned representation to 13 gesture classes.
The model contains approximately 19,405 trainable parameters, making it computationally efficient and suitable for real-time inference.

### 2.1.4 Dataset and Detection Challenges and Solution
A major issue involved images containing two hands in the dataset  as only one hand landmarks was feed into the MLP . When detecting two hands, MediaPipe sometimes extracted landmarks from the non-gesture hand(sample images problem1, problem2), introducing label noise and limiting accuracy (~86%). 
             A simple logic was implemented to solve the problem for the dataset i.e. to use the landmarks from top positioned hand when two hands were detected. Based on this dataset-specific observation,  most of the images having two hands, usually have  the upper-positioned hand as the gesture making hand. 
This simple yet effective filtering logic reduced label noise and increased model accuracy to approximately 95%


### 2.1.5 Data Traceability and Project Structure Modification
Another limitation encountered during development was the loss of linkage between processed landmarks and the original images. Since the training pipeline stored only extracted landmark vectors and labels, the connection to the source images was removed. This made visualization, error analysis, and debugging difficult, particularly when analyzing misclassifications.
To address this, the project structure was revised to preserve image file paths alongside landmark features.

### 2.1.6  Wave Detection
The core idea of  Wave detection is that temporal motion can be detected by tracking landmarks trajectories across frames . The wave detector tracks wrist horizontal movement over a sliding window of frames. A waving gesture is confirmed only if sufficient horizontal displacement, minimum average speed, and multiple direction changes are detected. This approach provides lightweight temporal detection maintaining real-time performance. However,  the performance depends on manually selected thresholds (e.g., minimum displacement, speed, direction changes) so doesn’t generalize to variations in waving style, speed or orientation. 
 A recorded demonstration of the hand gesture recognition system is included to illustrate real-time classification performance and wave detection. 


## 2.2 Facial Emotion Recognition System

### 2.2.1 Overview
The Facial Emotion Recognition module is designed to classify human emotional states using facial landmark  extracted via MediaPipe’s Face Landmarker model. Instead of relying on raw pixel-based image , the system operates on geometric facial keypoints to reduce computational cost and focus on structural facial deformation.
Each detected face produces 478 facial landmarks(468 were used excluding iris landmarks), where each landmark contains three-dimensional coordinates (x, y, z). These landmarks represent critical facial regions including eyes, eyebrows, nose, lips, and jawline.

### 2.2.2 Initial Model: Multi-Layer Perceptron (MLP)
The initial implementation used an MLP with three hidden layers on flattened 468x3 facial landmarks and achieved only ~45% accuracy. This was due to loss of spatial relationships between facial keypoints. Flattening removed spatial relationships between landmarks. And there was no awareness of connectivity between facial regions.

### 2.2.3 Architectural Redesign: Graph Convolutional Network (GCN)
The architecture was redesigned using a Graph Convolutional Network (GCN) to preserve facial topology and structural relationships. Instead of treating landmarks as a flat vector, they were modeled as a graph:
•	Nodes → 468 facial landmarks
•	Edges → MediaPipe  face connectivity (Used only Important ones)
•	Node Features → (x, y, z) coordinates
Adjacency matrix(edge) was constructed using only emotionally relevant facial regions like eyes, eyebrows, lips, jawline, mouth, etc. Non expressive landmarks were excluded.
This transformation preserved the geometric structure of the face. By modeling facial landmarks as a graph rather than a flat vector, the system preserved anatomical structure and significantly improved classification capability increasing model performance from ~44% to ~55%.

### 2.2.4 Processing Pipeline
The system uses AffectNet subset image dataset which consists of images with labelled emotions. From the dataset, face landmarks are extracted using Mediapipe’s Face Landmarker model followed by preprocessing, graph construction and emotion classification. The overall workflow is illustrated conceptually as:

``` Input Frame → Face Detection → Landmark Extraction → Preprocessing →Features Dataset → Graph Construction and Augmentation → Data Loader → GCN → Emotion Prediction ```

### 2.2.5 GCN Network Architecture
Architecture:
- Three GCNConv layers with BatchNorm and ReLU activations
- Global mean and max pooling to aggregate node features
- Concatenation with expression features (e.g., handcrafted descriptors)
- Two fully connected layers with dropout for classification This representation is passed through fully connected layers to classify the input into 7 facial emotion categories. Dropout regularization is applied to improve generalization.
The total number of trainable parameters in the network is:
109,713 parameters

### 2.2.6 Limitations and Challenges
- Dataset and Label Complexity: Emotions such as Fear vs Surprise, Sadness vs Neutral , Disgust vs Angry have similar or overlapping facial patterns.
- Landmarks Extraction: System relies entirely on Mediapipe for landmark detection. Performance decrease when face is partially appeared, facial accessories(glasses, masks) interfere.
- Static Frame Limitation: Real emotions are temporal process. Example: A smile gradually forms. But the system classifies emotion on single frame.

### 2.2.7 Normalization and Feature Expression
Facial landmarks were centered using centroid subtraction and scaled using RMS normalization for pose invariance. 
Additional geometric expression features were engineered, including mouth openness, eye openness, brow height, jaw drop, and mouth width. 
These ratios improved emotion separability beyond raw coordinates

### 2.2.8 Class Imbalance:
- Class imbalance was addressed using weighted loss functions and minority-class augmentation. 
- Certain emotions (e.g., Surprise vs Fear, Angry vs Disgust) exhibited confusion due to similar muscle patterns. 
- Despite high validation accuracy (e.g., Happy ~88%), webcam inference initially failed to generalize.
    
    A recorded demonstration of the facial emotion recognition system is provided to showcase real-time inference and prediction.

## 2.3 Integrated Multimodal System

The final system integrates both recognition models into a single real-time webcam application. A frame is captured using OpenCV and the same frame input is processed by face and hand pipelines independently one after another. The hand module performs immediate single frame inference combined with wave detection. But in this integrated multimodal, the 3 frame averaging was used for face emotion model to make the predictions  more stable and reduce flickering between emotions.
The architecture follows a modular structure:
```
Webcam Frame
      ↓
MediaPipe Landmark Extraction
      ↓
Preprocessing (Normalization)
      ↓
     ┌───────────────┐
     │               │
Face GCN Model   Hand MLP Model
     │               │
Emotion Output   Gesture Output
     └───────┬───────┘
             ↓
Multimodal Display Overlay
```

Both pipelines operate independently but share the same frame input. 
                       A recorded demonstration of the multimodal system is included. 
The video showcases simultaneous face emotion recognition, hand gesture 
classification, wave detection, and unified display overlay in real time.

# 3. Results Summary

Hand Gesture Recognition:
Accuracy improved from 86% to 94% after multi-hand filtering.
Model Training Time : 0.54 minutes (GPU)
Landmark Extraction Time : 14.72 minutes
MLP parameters: 19,405

Facial Emotion Recognition:
MLP baseline (~44%) significantly improved to (~56%) after transitioning to GCN.
Model Training Time : 54.33 minutes (GPU)
Landmark Extraction Time : 7.80 minutes 
GCN parameters: 109,713

The multimodal system achieves real-time inference at approximately 20–30 FPS during live webcam testing.
Both models remain computationally efficient, demonstrating fast training, lightweight architecture, and suitable for real-time deployment.

# 4. Challenges and Limitations

## 4.1 Mediapipe Integration Challenges
The multimodal system relies on MediaPipe’s Landmarker for extracting facial and hand landmarks. However, integrating MediaPipe into the pipeline required substantial experimentation and debugging.

- RGB/BGR Mismatch:  

Issues encountered included RGB/BGR mismatches. OpenCV processes images in BGR format, while MediaPipe expects RGB input. This resulted in unstable detection and inconsistent landmark extraction.
- API Deprecation:    

 Earlier versions of MediaPipe provided the high-level .solutions API (e.g., mp.solutions.hands, mp.solutions.face_mesh). This API has since been deprecated and replaced by the newer Tasks and Landmarker APIs. The transition required modifying drawing utilities and Handling timestamp based inference in VIDEO mode.
                Stabilizing landmark extraction became a critical early milestone before any model experimentation could proceed.


## 4.2	GCN Implementation Challenges
Challenges included understanding graph-based data representation and GCN, constructing adjacency matrix, graph batch processing, , inconsistent landmark shapes, tensor dimension mismatches, etc. 

## 4.3	Domain Shift
- A domain shift between dataset images and webcam data was identified. 
- Lighting, framing, and camera characteristics reduced real-time performance. 

# 5.  Future Improvements
- Combine GCN with temporal modeling (LSTM/Transformer)
- Hybrid model using both landmarks and image features
- Domain adaptation techniques.
- Extend the current hand gesture recognition system to a sign language recognition framework

# 6. Engineering Lessons Learned
- Preprocessing quality strongly affects model performance.
- Structured data benefits from graph-based architectures.
- Real-time deployment revealed domain shift between training data and live webcam input.
- Visualization tools and dataset traceability were essential for identifying preprocessing inconsistencies.

# 7. Conclusion
This project demonstrates the design and implementation of lightweight, real-time computer vision systems—hand gesture recognition using a Multi-Layer Perceptron (MLP) and facial emotion recognition using a Graph Convolutional Network (GCN)—along with their integration into a unified multimodal framework using landmarks rather than pixel based CNN approaches. The hand gesture system achieved(~94-95%) near production robustness. The facial emotion system demonstrated the advantages of graph based modeling over a baseline MLP.

