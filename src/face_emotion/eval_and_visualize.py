import matplotlib.pyplot as plt
import os
import shutil
import cv2  
import torch, random, numpy as np
import pickle
import seaborn as sns



# Confusion matrix and Classification report
def confusion_matrix_and_classification_report(all_labels, all_preds, class_names):
    
    from sklearn.metrics import confusion_matrix, classification_report
    print("Classification Report:")
    print(classification_report(all_labels, all_preds))

    # Confusion Matrix
    c_m = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(10, 10))
    sns.heatmap(c_m, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    plt.show()
    return c_m

# Per Class Accuracy
def per_class_accuracy(cm, class_names):
    class_accuracies = cm.diagonal() / cm.sum(axis=1) * 100
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(x=class_names, y=class_accuracies)
    ax.set_title("Per Class Accuracy")
    ax.set_xlabel("Class")
    ax.set_ylabel("Accuracy")
    for container in ax.containers:
        ax.bar_label(container, fmt='%.1f%%', padding=1)
    plt.show()
    

# Error Analysis
def error_analysis(all_labels, all_preds, test_paths, class_names):
    random.seed(42)
    misclassified_indices = [i for i, (true, pred) in enumerate(zip(all_labels, all_preds)) if true != pred]
    total_mis = len(misclassified_indices)
    print(f"Total misclassified samples: {total_mis}")
    random_sample_indices = random.sample(misclassified_indices, min(15, total_mis))
    
    fig, axes = plt.subplots(3, 5, figsize=(15, 8))
    for ax, idx in zip(axes.flatten(), random_sample_indices):  # Show 10 misclassified samples
        img = cv2.imread(test_paths[idx])[:, :, ::-1]  # Read and convert BGR to RGB
        true_label = all_labels[idx]
        pred_label = all_preds[idx]
        
        ax.imshow(img.astype(np.uint8))
        ax.set_title(f"True: {class_names[true_label]}, \nPredicted: {class_names[pred_label]}")
        ax.axis('off')
        
    plt.tight_layout()
    plt.show()
  
  
# Plot Training Loss, Accuracy, Training Time, and Comparison
def plot_loss_acc(pickle_file):
    # Load the results from pickle files
    with open(pickle_file, 'rb') as f:
            results = pickle.load(f)

    # Plot training loss and validation accuracy 
    fig, ax = plt.subplots(1, 3, figsize=(18, 5))
    
    # Load training results
    training_result = results['face_emotion'] 
    
    # Plot Train Loss and Val Accuracy
    ax[0].plot(training_result["train_losses"], label="Train Loss", marker='o')
    ax[0].set_title("Training Loss and Validation Accuracy over Epochs")
    ax[0].set_xlabel("Epochs")
    ax[0].set_ylabel("Training Loss")
    ax[0].grid(True)
    ax[0].legend()
    
    # Validation Accuracy on Right y axis
    ax1 = ax[0].twinx()
    ax1.plot(training_result["val_accuracies"], label="Val Accuracy", color='orange', marker='*')  
    ax1.set_ylabel("Validation Accuracy", color='orange')
    ax1.tick_params(axis='y', labelcolor='orange')
   
    # Plot Landmarks Extraction and Model Training Time 
    ax[1].bar(["Landmarks Extraction Time", "Model Training Time"], 
              [training_result["landmark_extraction_time"]/60, training_result["training_time"]/60], color=["g", "m"])
    ax[1].set_title("Landmarks Extraction Time vs Model Training Time (in minutes)")
    ax[1].set_ylabel("Time (minutes)")
    for container in ax[1].containers:
        ax[1].bar_label(container, fmt='%.2f', padding=2)   
        
    # Plot Best Accuracy vs Final Test Accuracy
    best_val_acc = max(training_result["val_accuracies"])
    best_acc = training_result['best_acc']
    ax[2].bar(["Best Balanced Accuracy", "Best Val Accuracy"], [best_acc, 
                                                         best_val_acc], color=["r", "b"])  
    ax[2].set_title("Balanced Accuracy vs Best Val Accuracy")
    ax[2].set_ylabel("Accuracy")
    for container in ax[2].containers:
        ax[2].bar_label(container, fmt='%.2f%%', padding=2)

    plt.tight_layout()
    plt.show()
    
