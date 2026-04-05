import torch
import torch.nn as nn
from tqdm import tqdm
from sklearn.metrics import accuracy_score
import time
import os

def train_model(model, train_loader, criterion, optimizer, device):
    """Train the model"""
    model.train()
    total_loss = 0

    for landmarks, labels in tqdm(train_loader, desc="Training"):
        inputs, labels = landmarks.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * inputs.size(0)

    avg_loss = total_loss / len(train_loader.dataset)
    print(f"Average Loss: {avg_loss:.4f}")
    return avg_loss


def eval_model(model, data_loader, device, split='Validation'):
    """Evaluate the model"""
    # Evaluation
    model.eval()
    all_preds, all_labels = [], []

    with torch.no_grad():
        for batch in tqdm(data_loader, desc=f"Evaluating {split}"):
            landmarks, labels, *extra = batch # extra to handle image paths if present in test set
            inputs, labels = landmarks.to(device), labels.to(device)
            preds = model(inputs).argmax(dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    acc = accuracy_score(all_labels, all_preds)
    if split == 'Test':
        return acc, all_preds, all_labels
    
    print(f"{split} Accuracy: {acc*100:.2f}%\n")
    return acc

# Training Pipeline
def train_epochs(model, train_loader, val_loader, test_loader, criterion, optimizer, device, num_epochs, save_path):
    ''' Train model for num_epochs and return results'''

    # Initialize variables
    best_acc = 0.0          # Track best accuracy
    train_losses = []
    val_accuracies = []

    # Early stopping tracking
    epochs_no_improve = 0
    patience = 7           # Number of epochs to wait for improvement

    # Track training time for all epochs
    total_training_time = 0.0

    for epoch in range(num_epochs):
        print(f'\nEpoch {epoch+1}/{num_epochs}')
        print('-' * 40)

        # Training phase
        start_time = time.time()
        train_loss = train_model(model, train_loader, criterion, optimizer, device)
        total_training_time += time.time() - start_time

        # Validation phase
        val_acc = eval_model(model, val_loader, device, split='Validation')

        # Append losses and accuracies
        train_losses.append(train_loss)
        val_accuracies.append(val_acc)

        # Early stopping check
        if val_acc > best_acc:
            best_acc = val_acc
            epochs_no_improve = 0
            # Save the best model
            torch.save(model.state_dict(), save_path)
            print(f"  ✓ New best!  ValAcc: {val_acc:.2f}%")
            
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print("Early stopping triggered.")
                break


    print(f'Best validation accuracy: {best_acc*100:.2f}%\n')
    print("Testing:")
    # Load the best model
    model.load_state_dict(torch.load(save_path, map_location=device))
    # Test Evaluation
    test_acc, all_preds, all_labels = eval_model(model, test_loader, device, split="Test")
    print(f'Final Test accuracy: {test_acc*100:.3f}')
    

    return train_losses, val_accuracies, total_training_time, test_acc, all_preds, all_labels