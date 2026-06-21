import argparse
import matplotlib.pyplot as plt
import os
from train import train_model

def plot_comparison_curves(history_baseline, history_softmax, history_decay, history_both):
    epochs = range(1, len(history_baseline['val_loss']) + 1)
    
    plt.figure(figsize=(15, 6))
    
    # Validation Loss plot
    plt.subplot(1, 2, 1)
    plt.plot(epochs, history_baseline['val_loss'], 'r-o', label='Baseline (Sigmoid, Const LR)')
    plt.plot(epochs, history_softmax['val_loss'], 'b-^', label='Softmax Only (Softmax, Const LR)')
    plt.plot(epochs, history_decay['val_loss'], 'g-s', label='Decaying LR Only (Sigmoid, Decay LR)')
    plt.plot(epochs, history_both['val_loss'], 'm-d', label='Both (Softmax, Decay LR)')
    plt.title('Validation Loss Comparison')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    
    # Validation Accuracy plot
    plt.subplot(1, 2, 2)
    plt.plot(epochs, [a * 100 for a in history_baseline['val_acc']], 'r-o', label='Baseline (Sigmoid, Const LR)')
    plt.plot(epochs, [a * 100 for a in history_softmax['val_acc']], 'b-^', label='Softmax Only (Softmax, Const LR)')
    plt.plot(epochs, [a * 100 for a in history_decay['val_acc']], 'g-s', label='Decaying LR Only (Sigmoid, Decay LR)')
    plt.plot(epochs, [a * 100 for a in history_both['val_acc']], 'm-d', label='Both (Softmax, Decay LR)')
    plt.title('Validation Accuracy Comparison')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy (%)')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    comparison_img_path = 'model_comparison.png'
    plt.savefig(comparison_img_path)
    print(f"\nSaved 4-way validation comparison plot to '{comparison_img_path}'")
    plt.close()

def print_comparison_table(m_base, m_soft, m_decay, m_both):
    print("\n" + "="*85)
    print("                      4-WAY MODEL CONFIGURATION COMPARISON RESULTS")
    print("="*85)
    print(f"| Metric       | Baseline (Sigmoid/Const) | Softmax Only | Decaying LR Only | Both (Softmax/Decay) |")
    print(f"|--------------|--------------------------|--------------|------------------|----------------------|")
    print(f"| Accuracy     | {m_base['accuracy']*100:.2f}%                  | {m_soft['accuracy']*100:.2f}%        | {m_decay['accuracy']*100:.2f}%           | {m_both['accuracy']*100:.2f}%              |")
    print(f"| Precision    | {m_base['precision']*100:.2f}%                  | {m_soft['precision']*100:.2f}%        | {m_decay['precision']*100:.2f}%           | {m_both['precision']*100:.2f}%              |")
    print(f"| Recall       | {m_base['recall']*100:.2f}%                  | {m_soft['recall']*100:.2f}%        | {m_decay['recall']*100:.2f}%           | {m_both['recall']*100:.2f}%              |")
    print(f"| F1-Score     | {m_base['f1']*100:.2f}%                  | {m_soft['f1']*100:.2f}%        | {m_decay['f1']*100:.2f}%           | {m_both['f1']*100:.2f}%              |")
    print("="*85)
    
    for label, cm in [("Baseline", m_base['confusion_matrix']), 
                      ("Softmax Only", m_soft['confusion_matrix']), 
                      ("Decaying LR Only", m_decay['confusion_matrix']), 
                      ("Both (Softmax + Decay)", m_both['confusion_matrix'])]:
        print(f"\nConfusion Matrix ({label}):")
        print(f"                   Actual RealArt   Actual AiArt")
        print(f"Predicted RealArt:      {cm['tn']:<14} {cm['fn']:<12}")
        print(f"Predicted AiArt:        {cm['fp']:<14} {cm['tp']:<12}")
        print("-" * 50)
    print("="*85)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Train and Compare 4 Model Configurations")
    parser.add_argument('--epochs', type=int, default=12, help='Number of epochs to train each configuration')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size for training')
    parser.add_argument('--lr', type=float, default=0.0003, help='Initial learning rate')
    args = parser.parse_args()

    print("\n" + "="*80)
    print(">>> RUN 1/4: Training Baseline Model (Sigmoid, Constant LR)")
    print("="*80)
    history_base, metrics_base = train_model(
        ai_dir="AiArtData",
        real_dir="RealArt",
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        normalize=True,
        use_softmax=False,
        decay_lr=False
    )

    print("\n" + "="*80)
    print(">>> RUN 2/4: Training Softmax Only Model (Softmax, Constant LR)")
    print("="*80)
    history_soft, metrics_soft = train_model(
        ai_dir="AiArtData",
        real_dir="RealArt",
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        normalize=True,
        use_softmax=True,
        decay_lr=False
    )

    print("\n" + "="*80)
    print(">>> RUN 3/4: Training Decaying LR Only Model (Sigmoid, Decaying LR)")
    print("="*80)
    history_decay, metrics_decay = train_model(
        ai_dir="AiArtData",
        real_dir="RealArt",
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        normalize=True,
        use_softmax=False,
        decay_lr=True
    )

    print("\n" + "="*80)
    print(">>> RUN 4/4: Training Both Model (Softmax, Decaying LR)")
    print("="*80)
    history_both, metrics_both = train_model(
        ai_dir="AiArtData",
        real_dir="RealArt",
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        normalize=True,
        use_softmax=True,
        decay_lr=True
    )

    # Plot comparisons
    plot_comparison_curves(history_base, history_soft, history_decay, history_both)

    # Print summary table
    print_comparison_table(metrics_base, metrics_soft, metrics_decay, metrics_both)
