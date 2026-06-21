import argparse
import os
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from dataset import get_data_loaders
from model import CustomCNN

def train_model(ai_dir, real_dir, epochs=15, batch_size=32, lr=0.0003, normalize=True, use_softmax=False, decay_lr=False):
    # 1. Device selection
    # We will use CPU because the installed PyTorch is incompatible with this specific GPU model's compute capability.
    # On a model of this size, CPU training is very fast.
    device = torch.device("cpu")
    print(f"Using device: {device}")

    # 2. Get DataLoaders
    train_loader, val_loader, test_loader = get_data_loaders(ai_dir, real_dir, batch_size=batch_size, normalize=normalize)

    # 3. Instantiate the Model and move it to our target device (CPU)
    model = CustomCNN(use_softmax=use_softmax).to(device)

    # 4. Loss Function (Criterion)
    # If using Softmax, we use Cross-Entropy Loss on 2 logits.
    # If using Sigmoid, we use Binary Cross-Entropy Loss on 1 probability.
    if use_softmax:
        criterion = nn.CrossEntropyLoss()
    else:
        criterion = nn.BCELoss()

    # 5. Optimizer
    # Adam (Adaptive Moment Estimation) dynamically adjusts the learning rate for each network parameter.
    optimizer = optim.Adam(model.parameters(), lr=lr)

    # Learning rate scheduler
    if decay_lr:
        # ExponentialLR decays the learning rate by a gamma factor every epoch.
        # Starting lr=0.0003, gamma=0.97
        scheduler = optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.97)
    else:
        scheduler = None

    # Keep track of history for plotting
    history = {
        'train_loss': [], 'train_acc': [],
        'val_loss': [], 'val_acc': []
    }

    best_val_loss = float('inf')
    if use_softmax and decay_lr:
        model_save_path = "custom_model_softmax_decay.pth"
    elif use_softmax:
        model_save_path = "custom_model_softmax_only.pth"
    elif decay_lr:
        model_save_path = "custom_model_sigmoid_decay.pth"
    else:
        model_save_path = "custom_model_sigmoid_baseline.pth" if normalize else "custom_model_unnormalized.pth"

    print("\n=== Starting Training Loop ===")
    for epoch in range(epochs):
        # --- TRAINING PHASE ---
        model.train() # Set the model to training mode (enables Dropout, BatchNorm updates)
        running_loss = 0.0
        correct_train = 0
        total_train = 0

        # Log active learning rate
        current_lr = optimizer.param_groups[0]['lr']
        print(f"\n--- Epoch {epoch+1:02d}/{epochs:02d} (Learning Rate: {current_lr:.6f}) ---")

        for batch_idx, (images, labels) in enumerate(train_loader):
            # Move data to the selected device (CPU)
            images = images.to(device)
            labels = labels.to(device)

            # Step A: Clear previous gradients
            optimizer.zero_grad()

            # Step B: Forward Pass
            outputs = model(images)

            # Step C: Compute the Loss & Predictions
            if use_softmax:
                # outputs has shape [Batch, 2], labels has shape [Batch].
                # CrossEntropyLoss expects targets of type Long.
                loss = criterion(outputs, labels.long())
                predictions = outputs.argmax(dim=1).float()
            else:
                # outputs has shape [Batch, 1], view(-1) flattens to [Batch].
                outputs = outputs.view(-1)
                loss = criterion(outputs, labels)
                predictions = (outputs >= 0.5).float()

            # Step D: Backward Pass (Backpropagation)
            loss.backward()

            # Step E: Optimizer Step
            optimizer.step()

            # Collect metrics for display
            running_loss += loss.item() * images.size(0)
            correct_train += (predictions == labels).sum().item()
            total_train += labels.size(0)

        epoch_train_loss = running_loss / total_train
        epoch_train_acc = correct_train / total_train

        # --- VALIDATION PHASE ---
        model.eval() # Set model to evaluation mode (disables Dropout, freezes BatchNorm stats)
        running_val_loss = 0.0
        correct_val = 0
        total_val = 0

        # Disabling gradient computation saves memory and speeds up evaluation
        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device)
                labels = labels.to(device)

                outputs = model(images)
                if use_softmax:
                    loss = criterion(outputs, labels.long())
                    predictions = outputs.argmax(dim=1).float()
                else:
                    outputs = outputs.view(-1)
                    loss = criterion(outputs, labels)
                    predictions = (outputs >= 0.5).float()

                running_val_loss += loss.item() * images.size(0)
                correct_val += (predictions == labels).sum().item()
                total_val += labels.size(0)

        epoch_val_loss = running_val_loss / total_val
        epoch_val_acc = correct_val / total_val

        # Step LR decay after epoch
        if scheduler is not None:
            scheduler.step()

        # Log epoch history
        history['train_loss'].append(epoch_train_loss)
        history['train_acc'].append(epoch_train_acc)
        history['val_loss'].append(epoch_val_loss)
        history['val_acc'].append(epoch_val_acc)

        print(f"Epoch {epoch+1:02d}/{epochs:02d} | "
              f"Train Loss: {epoch_train_loss:.4f} - Train Acc: {epoch_train_acc*100:.2f}% | "
              f"Val Loss: {epoch_val_loss:.4f} - Val Acc: {epoch_val_acc*100:.2f}%")

        # Save model if it's the best so far based on validation loss
        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            # Save state dictionary (the weights of the model)
            torch.save(model.state_dict(), model_save_path)
            print(f"--> Saved best model weights to {model_save_path}")

    print("\nTraining completed!")
    
    # 6. Save Plot of Learning Curves
    plot_training_curves(history)
    
    # 7. Evaluate on the Test Set
    test_metrics = evaluate_test_set(model, model_save_path, test_loader, device)

    return history, test_metrics


def plot_training_curves(history):
    epochs = range(1, len(history['train_loss']) + 1)
    
    plt.figure(figsize=(12, 5))
    
    # Loss plot
    plt.subplot(1, 2, 1)
    plt.plot(epochs, history['train_loss'], 'b-o', label='Training Loss')
    plt.plot(epochs, history['val_loss'], 'r-o', label='Validation Loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    
    # Accuracy plot
    plt.subplot(1, 2, 2)
    plt.plot(epochs, [a * 100 for a in history['train_acc']], 'b-o', label='Training Accuracy')
    plt.plot(epochs, [a * 100 for a in history['val_acc']], 'r-o', label='Validation Accuracy')
    plt.title('Training and Validation Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy (%)')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig('training_curves.png')
    print("Saved training loss and accuracy plots to 'training_curves.png'")
    plt.close()


def evaluate_test_set(model, weights_path, test_loader, device):
    """Loads best saved weights and runs evaluation on the unseen test set."""
    print("\n=== Evaluating on the Unseen Test Set ===")
    if os.path.exists(weights_path):
        model.load_state_dict(torch.load(weights_path))
        print(f"Loaded weights from {weights_path}")
    
    model.eval()
    correct = 0
    total = 0
    
    # True Positives, False Positives, True Negatives, False Negatives for metric calculation
    tp = fp = tn = fn = 0
    
    use_softmax = getattr(model, 'use_softmax', False)
    
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = model(images)
            if use_softmax:
                predictions = outputs.argmax(dim=1).float()
            else:
                outputs = outputs.view(-1)
                predictions = (outputs >= 0.5).float()
            
            correct += (predictions == labels).sum().item()
            total += labels.size(0)
            
            for p, l in zip(predictions, labels):
                if p == 1.0 and l == 1.0:
                    tp += 1
                elif p == 1.0 and l == 0.0:
                    fp += 1
                elif p == 0.0 and l == 0.0:
                    tn += 1
                elif p == 0.0 and l == 1.0:
                    fn += 1

    accuracy = correct / total
    
    # Avoid division by zero
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    
    print("\n--- Test Set Metrics ---")
    print(f"Accuracy:  {accuracy*100:.2f}%")
    print(f"Precision: {precision*100:.2f}% (How many predicted AI arts were actually AI)")
    print(f"Recall:    {recall*100:.2f}% (How many actual AI arts were correctly identified)")
    print(f"F1-Score:  {f1*100:.2f}% (Balanced score of Precision and Recall)")
    
    print("\n--- Confusion Matrix ---")
    print(f"                   Actual RealArt   Actual AiArt")
    print(f"Predicted RealArt:      {tn:<14} {fn:<12}")
    print(f"Predicted AiArt:        {fp:<14} {tp:<12}")
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'confusion_matrix': {'tn': tn, 'fp': fp, 'fn': fn, 'tp': tp}
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Train custom CNN Classifier from Scratch")
    parser.add_argument('--epochs', type=int, default=12, help='Number of epochs to train')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size for training')
    parser.add_argument('--lr', type=float, default=0.0003, help='Learning rate')
    parser.add_argument('--no-normalize', action='store_true', help='Disable image normalization')
    parser.add_argument('--use-softmax', action='store_true', help='Use softmax output with CrossEntropyLoss')
    parser.add_argument('--decay-lr', action='store_true', help='Decay the learning rate over epochs')
    args = parser.parse_args()

    train_model(
        ai_dir="AiArtData",
        real_dir="RealArt",
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        normalize=not args.no_normalize,
        use_softmax=args.use_softmax,
        decay_lr=args.decay_lr
    )
