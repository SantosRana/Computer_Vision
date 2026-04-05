# Dataset Modification Log  
_Project: Face Emotion & Hand Gesture Recognition_

## Overview
This document explains the changes made to the original datasets during preprocessing and augmentation. The goal was to improve class balance, enhance generalization, and ensure geometry-preserving transformations.

## 1. Hand Gesture Recognition (HaGRID Subset)
- **Source**: HaGRID dataset (subset).
The dataset was downloaded and split into train and test set analyzing the struture of folder downloaded. Train set was again split into train and val before feeding into the model.
- **Labels used**: 13 selected gesture classes out of the full set.(Palm, Fist, Peace, Ok, One, Rock, Like, Call, Three, Four, Mute, Stop, Dislike)
- **Reasoning**: Focused on the most relevant gestures for project scope.

---

## 2. Face Emotion Recognition (AffectNet Subset)
- **Source**: AffectNet dataset (subset).
- **Labels used**: 7 emotion categories (Happy, Sad, Angry, Surprise, Neutral, Disgust, Fear).
- **Resplitting**:
  - Reorganized the subset into **train / validation / test** splits.
  - Ensured balanced distribution across splits.
- **Reasoning**: The contempt class was removed due to substantial semantic and visual overlap with other emotions, which led to ambiguous labels and reduced classification clarity.

## 3. Final Dataset
- **Hand Gestures**: 13 labels, split into train/test and   
- **Face Emotions**: 7 labels, resplit into train/val/test, balanced with augmentation. 

