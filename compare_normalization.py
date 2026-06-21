import argparse
import matplotlib.pyplot as plt
from train import train_model

def plot_comparison_curves(history_norm, history_unnorm):
    epochs = range(1, len(history_norm['train_loss']) + 1)
    
    plt.figure(figsize=(14, 6))
    
    # Loss plot
    plt.subplot(1, 2, 1)
    plt.plot(epochs, history_norm['train_loss'], 'b-o', label='Normalized Train Loss')
    plt.plot(epochs, history_norm['val_loss'], 'b--s', label='Normalized Val Loss')
    plt.plot(epochs, history_unnorm['train_loss'], 'r-o', label='Unnormalized Train Loss')
    plt.plot(epochs, history_unnorm['val_loss'], 'r--s', label='Unnormalized Val Loss')
    plt.title('Loss Comparison')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    
    # Accuracy plot
    plt.subplot(1, 2, 2)
    plt.plot(epochs, [a * 100 for a in history_norm['train_acc']], 'b-o', label='Normalized Train Acc')
    plt.plot(epochs, [a * 100 for a in history_norm['val_acc']], 'b--s', label='Normalized Val Acc')
    plt.plot(epochs, [a * 100 for a in history_unnorm['train_acc']], 'r-o', label='Unnormalized Train Acc')
    plt.plot(epochs, [a * 100 for a in history_unnorm['val_acc']], 'r--s', label='Unnormalized Val Acc')
    plt.title('Accuracy Comparison')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy (%)')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig('normalization_comparison.png')
    print("Saved combined comparison plot to 'normalization_comparison.png'")
    plt.close()

def print_comparison_table(metrics_norm, metrics_unnorm):
    print("\n" + "="*60)
    print("        NORMALIZATION COMPARISON RESULTS")
    print("="*60)
    print(f"| Metric       | Normalized Model | Unnormalized Model |")
    print(f"|--------------|------------------|--------------------|")
    print(f"| Accuracy     | {metrics_norm['accuracy']*100:.2f}%           | {metrics_unnorm['accuracy']*100:.2f}%             |")
    print(f"| Precision    | {metrics_norm['precision']*100:.2f}%           | {metrics_unnorm['precision']*100:.2f}%             |")
    print(f"| Recall       | {metrics_norm['recall']*100:.2f}%           | {metrics_unnorm['recall']*100:.2f}%             |")
    print(f"| F1-Score     | {metrics_norm['f1']*100:.2f}%           | {metrics_unnorm['f1']*100:.2f}%             |")
    print("="*60)
    
    print("\nConfusion Matrix (Normalized):")
    cm_n = metrics_norm['confusion_matrix']
    print(f"                   Actual RealArt   Actual AiArt")
    print(f"Predicted RealArt:      {cm_n['tn']:<14} {cm_n['fn']:<12}")
    print(f"Predicted AiArt:        {cm_n['fp']:<14} {cm_n['tp']:<12}")
    
    print("\nConfusion Matrix (Unnormalized):")
    cm_u = metrics_unnorm['confusion_matrix']
    print(f"                   Actual RealArt   Actual AiArt")
    print(f"Predicted RealArt:      {cm_u['tn']:<14} {cm_u['fn']:<12}")
    print(f"Predicted AiArt:        {cm_u['fp']:<14} {cm_u['tp']:<12}")
    print("="*60)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Train and Compare Normalized vs Unnormalized Inputs")
    parser.add_argument('--epochs', type=int, default=12, help='Number of epochs to train')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size for training')
    parser.add_argument('--lr', type=float, default=0.0003, help='Learning rate')
    args = parser.parse_args()

    print("\n>>> Run 1: Training WITH Normalization...")
    history_norm, metrics_norm = train_model(
        ai_dir="AiArtData",
        real_dir="RealArt",
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        normalize=True
    )

    print("\n>>> Run 2: Training WITHOUT Normalization...")
    history_unnorm, metrics_unnorm = train_model(
        ai_dir="AiArtData",
        real_dir="RealArt",
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        normalize=False
    )

    # Plot both curves overlaid
    plot_comparison_curves(history_norm, history_unnorm)

    # Print final side-by-side performance results
    print_comparison_table(metrics_norm, metrics_unnorm)
