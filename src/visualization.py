import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, List, Optional
from .data_loader import CLASS_NAMES

def plot_training_curves(
    history: Dict[str, List[float]],
    save_path: Optional[str] = None
):
    epochs = range(1, len(history['train_loss']) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(epochs, history['train_loss'], 'b-', label='Train Loss', linewidth=2)
    ax1.plot(epochs, history['val_loss'], 'r-', label='Val Loss', linewidth=2)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss', fontsize=12)
    ax1.set_title('Training and Validation Loss', fontsize=14)
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)

    ax2.plot(epochs, history['val_accuracy'], 'g-', label='Val Accuracy', linewidth=2)
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Accuracy', fontsize=12)
    ax2.set_title('Validation Accuracy', fontsize=14)
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Training curves saved to {save_path}")

    plt.close()


def plot_confusion_matrix(
    confusion_matrix: np.ndarray,
    save_path: Optional[str] = None
):
    fig, ax = plt.subplots(figsize=(12, 10))

    im = ax.imshow(confusion_matrix, cmap='Blues')

    ax.set_xticks(np.arange(len(CLASS_NAMES)))
    ax.set_yticks(np.arange(len(CLASS_NAMES)))
    ax.set_xticklabels(CLASS_NAMES, rotation=45, ha='right', fontsize=9)
    ax.set_yticklabels(CLASS_NAMES, fontsize=9)

    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    for i in range(len(CLASS_NAMES)):
        for j in range(len(CLASS_NAMES)):
            text = ax.text(j, i, confusion_matrix[i, j],
                          ha="center", va="center", color="black" if confusion_matrix[i, j] < confusion_matrix.max() / 2 else "white", fontsize=8)

    ax.set_xlabel('Predicted Label', fontsize=12)
    ax.set_ylabel('True Label', fontsize=12)
    ax.set_title('Confusion Matrix', fontsize=14)

    cbar = fig.colorbar(im, ax=ax)
    cbar.ax.tick_params(labelsize=10)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Confusion matrix saved to {save_path}")

    plt.close()


def visualize_first_layer_weights(
    weight_matrix: np.ndarray,
    input_dim: int = 12288,
    image_size: int = 64,
    num_channels: int = 3,
    save_path: Optional[str] = None,
    max_neurons: int = 64
):
    hidden_dim = weight_matrix.shape[0]
    num_to_show = min(max_neurons, hidden_dim)

    num_cols = 8
    num_rows = (num_to_show + num_cols - 1) // num_cols

    fig, axes = plt.subplots(num_rows, num_cols, figsize=(16, num_rows * 2))
    axes = axes.flatten() if num_rows > 1 else [axes] if num_rows == 1 else axes.flatten()

    for i in range(num_to_show):
        neuron_weights = weight_matrix[i, :]

        weights_normalized = (neuron_weights - neuron_weights.min()) / (neuron_weights.max() - neuron_weights.min() + 1e-8)

        weight_image = weights_normalized.reshape(image_size, image_size, num_channels)

        axes[i].imshow(weight_image)
        axes[i].axis('off')
        axes[i].set_title(f'N{i}', fontsize=8)

    for i in range(num_to_show, len(axes)):
        axes[i].axis('off')

    plt.suptitle('First Layer Hidden Neuron Weights (Input → Hidden1)', fontsize=14, y=1.02)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"First layer weights visualization saved to {save_path}")

    plt.close()


def visualize_error_samples(
    error_samples: List[Dict],
    save_path: Optional[str] = None,
    max_samples: int = 10
):
    if len(error_samples) == 0:
        print("No error samples to visualize")
        return

    num_to_show = min(max_samples, len(error_samples))
    num_cols = 3
    num_rows = (num_to_show + num_cols - 1) // num_cols

    fig, axes = plt.subplots(num_rows, num_cols, figsize=(12, num_rows * 4))
    if num_rows == 1:
        axes = axes.reshape(1, -1)
    axes = axes.flatten()

    mean = np.array([0.0, 0.0, 0.0])
    std = np.array([1.0, 1.0, 1.0])

    for i, sample in enumerate(error_samples[:num_to_show]):
        img = sample['image']

        img_denormalized = img * std + mean
        img_denormalized = np.clip(img_denormalized, 0, 1)

        axes[i].imshow(img_denormalized)
        axes[i].axis('off')
        axes[i].set_title(f"True: {sample['true_label']}\nPred: {sample['predicted_label']}", fontsize=10)

    for i in range(num_to_show, len(axes)):
        axes[i].axis('off')

    plt.suptitle('Misclassified Samples', fontsize=14, y=1.02)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Error samples visualization saved to {save_path}")

    plt.close()


def plot_hyperparameter_results(
    search_results: List[Dict],
    param_name: str,
    save_path: Optional[str] = None
):
    param_values = [r['params'][param_name] for r in search_results]
    val_accuracies = [r['val_accuracy'] for r in search_results]

    fig, ax = plt.subplots(figsize=(10, 6))

    if isinstance(param_values[0], (int, float)):
        unique_values = sorted(set(param_values))
        means = []
        stds = []
        for val in unique_values:
            accs = [acc for v, acc in zip(param_values, val_accuracies) if v == val]
            means.append(np.mean(accs))
            stds.append(np.std(accs))

        ax.errorbar(unique_values, means, yerr=stds, marker='o', capsize=5, linewidth=2, markersize=8)
        ax.set_xlabel(param_name, fontsize=12)
        ax.set_ylabel('Validation Accuracy', fontsize=12)
    else:
        unique_values = list(set(param_values))
        value_to_acc = {}
        for v, acc in zip(param_values, val_accuracies):
            if v not in value_to_acc:
                value_to_acc[v] = []
            value_to_acc[v].append(acc)

        means = [np.mean(value_to_acc[v]) for v in unique_values]
        ax.bar(range(len(unique_values)), means, tick_label=unique_values)
        ax.set_xticks(range(len(unique_values)))
        ax.set_xticklabels(unique_values, rotation=45, ha='right')
        ax.set_xlabel(param_name, fontsize=12)
        ax.set_ylabel('Validation Accuracy', fontsize=12)

    ax.set_title(f'Effect of {param_name} on Validation Accuracy', fontsize=14)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Hyperparameter results plot saved to {save_path}")

    plt.close()
