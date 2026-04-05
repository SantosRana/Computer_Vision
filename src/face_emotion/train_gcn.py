import os, time
import torch
import torch.nn as nn
from tqdm import tqdm
import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score

def train(model, loader, criterion, optimizer, device):
    """Train the EmotionGCN model for one epoch."""
    model.train()
    train_loss, train_correct, train_total = 0, 0, 0
    
    for data in tqdm(loader, desc="Training"):
        data = data.to(device)
        optimizer.zero_grad()
        
        out = model(data)
        loss = criterion(out, data.y)
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        
        train_loss += loss.item()
        pred = out.argmax(dim=1)
        train_correct += (pred == data.y).sum().item()
        train_total += data.y.size(0)
    
    train_acc = 100 * train_correct / train_total
    avg_train_loss = train_loss / len(loader)
    return avg_train_loss, train_acc


def evaluate(model, loader, criterion, device):
    """Evaluate the EmotionGCN model."""
    model.eval()
    total_loss = 0
    all_preds, all_labels = [], []
    
    with torch.no_grad():
        for data in tqdm(loader, desc="Evaluating"):
            data = data.to(device)
            out = model(data)
            loss = criterion(out, data.y)
            total_loss += loss.item()
            
            pred = out.argmax(dim=1)
            all_preds.extend(pred.cpu().numpy())
            all_labels.extend(data.y.cpu().numpy())
    
    return np.array(all_labels), np.array(all_preds), total_loss / len(loader)


def train_epochs(model, train_loader, val_loader, test_loader,
                 criterion, optimizer, device, save_path,
                 num_epochs=50, patience=15, scheduler=None):
    """Train model with early stopping and return results."""
    
    best_val_acc = 0
    best_balanced_acc = 0
    patience_counter = 0
    train_losses, val_accuracies = [], []
    best_model_state = None
    total_training_time = 0
    
    os.makedirs("weights", exist_ok=True)
    
    for epoch in range(num_epochs):
        print(f'Epoch {epoch+1}/{num_epochs}')
        print('-' * 40)

        # Training phase
        start_time = time.time()
        train_loss, train_acc = train(model, train_loader, criterion, optimizer, device)
        total_training_time += time.time() - start_time
        
        # Validation
        all_labels, all_preds, val_loss = evaluate(model, val_loader, criterion, device)
        val_acc = 100 * accuracy_score(all_labels, all_preds) 
        balanced_acc = 100 * balanced_accuracy_score(all_labels, all_preds)
        
        train_losses.append(train_loss)
        val_accuracies.append(val_acc)
        
        print(f"Train Loss/Acc : {train_loss:.4f} ({train_acc:5.2f}%) | "
              f"Val Loss/Acc : {val_loss:.4f} ({val_acc:5.2f}%) | "
              f"Balanced Acc : {balanced_acc:5.2f}%")
        
        # Save best model
        if balanced_acc > best_balanced_acc:
            best_balanced_acc = balanced_acc
            best_val_acc = val_acc
            patience_counter = 0
            best_model_state = model.state_dict()
            torch.save(best_model_state, save_path)
            print(f"  ✓ New best! BalAcc: {balanced_acc:.2f}%, ValAcc: {val_acc:.2f}%")
        else:
            patience_counter += 1
        
        # Early stopping
        if patience_counter >= patience:
            print(f"\n{'='*60}")
            print(f"Early stopping at epoch {epoch+1}")
            break
        
        # Per-class accuracy
        per_class_acc = []
        for i in range(7):
            mask = (all_labels == i)
            if mask.sum() > 0:
                class_acc = 100 * (all_preds[mask] == i).sum() / mask.sum()
                per_class_acc.append(class_acc)
            else:
                per_class_acc.append(0.0)
        
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print("         Per-class:", " ".join([f"C{i}:{acc:4.1f}%" for i, acc in enumerate(per_class_acc)]))
        
        # Scheduler step
        if scheduler is not None:
            scheduler.step(balanced_acc)
    
    print("Testing:")
    # Load the best model
    model.load_state_dict(torch.load(save_path, map_location=device))
    # Evaluate on test dataset
    test_labels, test_preds, _ = evaluate(model, test_loader, criterion, device)
    acc = accuracy_score(test_labels, test_preds)
    bal_acc = balanced_accuracy_score(test_labels, test_preds)
    
    print(f"Test Acc: {acc*100:.2f}%, Balanced Accuracy: {bal_acc*100:.2f}")
    print(f"Total Training Time: {total_training_time:.2f} seconds")
    
    return train_losses, val_accuracies, best_balanced_acc, total_training_time, test_labels, test_preds