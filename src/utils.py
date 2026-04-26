import numpy as np
from typing import Dict, List, Tuple, Optional
import os

def set_random_seed(seed: int = 42):
    np.random.seed(seed)

def save_training_history(history: Dict[str, List[float]], save_path: str):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    np.savez(
        save_path,
        train_loss=np.array(history['train_loss']),
        val_loss=np.array(history['val_loss']),
        val_accuracy=np.array(history['val_accuracy']),
        best_val_acc=np.array([history['best_val_acc']])
    )

def load_training_history(load_path: str) -> Dict[str, List[float]]:
    data = np.load(load_path)
    return {
        'train_loss': data['train_loss'].tolist(),
        'val_loss': data['val_loss'].tolist(),
        'val_accuracy': data['val_accuracy'].tolist(),
        'best_val_acc': float(data['best_val_acc'])
    }

def calculate_class_weights(y_onehot: np.ndarray) -> np.ndarray:
    y_labels = np.argmax(y_onehot, axis=0)
    class_counts = np.bincount(y_labels)
    total = len(y_labels)
    class_weights = total / (len(class_counts) * class_counts + 1e-8)
    return class_weights

def denormalize_image(normalized_img: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    denorm = normalized_img * (std + 1e-8) + mean
    return np.clip(denorm, 0, 1)

def get_model_param_count(model) -> Dict[str, int]:
    total_params = 0
    param_details = {}
    for key, value in model.params.items():
        count = value.size
        param_details[key] = count
        total_params += count
    param_details['total'] = total_params
    return param_details

def print_model_summary(model):
    print("=" * 60)
    print("MODEL SUMMARY")
    print("=" * 60)
    print(f"Input Dimension: {model.input_dim}")
    print(f"Hidden Dimension: {model.hidden_dim}")
    print(f"Output Dimension: {model.output_dim}")
    print(f"Activation: {model.activation_name}")
    print(f"Regularization Lambda: {model.reg_lambda}")
    print()
    print("Parameters:")
    for key, value in model.params.items():
        print(f"  {key}: {value.shape} -> {value.size} params")
    print(f"\nTotal Parameters: {get_model_param_count(model)['total']:,}")
    print("=" * 60)

def calculate_top_k_accuracy(y_pred_probs: np.ndarray, y_true: np.ndarray, k: int = 3) -> float:
    top_k_preds = np.argsort(y_pred_probs, axis=0)[-k:, :]
    y_labels = np.argmax(y_true, axis=0)
    correct = np.any(top_k_preds == y_labels.reshape(1, -1), axis=0)
    return np.mean(correct)

def get_incorrectly_classified_indices(predictions: np.ndarray, y_true: np.ndarray) -> np.ndarray:
    return np.where(predictions != y_true)[0]

def calculate_per_class_accuracy(predictions: np.ndarray, y_true: np.ndarray, num_classes: int) -> np.ndarray:
    accuracies = np.zeros(num_classes)
    for cls in range(num_classes):
        cls_mask = (y_true == cls)
        if np.sum(cls_mask) > 0:
            cls_correct = np.sum((predictions == y_true) & cls_mask)
            accuracies[cls] = cls_correct / np.sum(cls_mask)
    return accuracies

def batch_iterator(X: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool = True):
    n_samples = X.shape[1]
    indices = np.arange(n_samples)
    if shuffle:
        np.random.shuffle(indices)

    for start in range(0, n_samples, batch_size):
        end = min(start + batch_size, n_samples)
        batch_indices = indices[start:end]
        yield X[:, batch_indices], y[:, batch_indices]
