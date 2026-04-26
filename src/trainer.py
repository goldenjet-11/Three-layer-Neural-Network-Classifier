import numpy as np
import os
from typing import Dict, Tuple, Optional, List
from .model import MLPClassifier
from .optimizer import SGD, LearningRateScheduler, EarlyStopping

class Trainer:
    def __init__(
        self,
        model: MLPClassifier,
        optimizer: SGD,
        lr_scheduler: Optional[LearningRateScheduler] = None,
        early_stopping: Optional[EarlyStopping] = None,
        print_every: int = 10
    ):
        self.model = model
        self.optimizer = optimizer
        self.lr_scheduler = lr_scheduler
        self.early_stopping = early_stopping
        self.print_every = print_every

        self.train_losses = []
        self.val_losses = []
        self.val_accuracies = []
        self.best_val_acc = 0.0
        self.best_params = None

    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        epochs: int,
        batch_size: int,
        save_path: Optional[str] = None
    ) -> Dict[str, List[float]]:
        n_train = X_train.shape[1]
        n_batches = (n_train + batch_size - 1) // batch_size

        for epoch in range(epochs):
            epoch_loss = 0.0
            num_batches = 0

            if self.lr_scheduler is not None:
                current_lr = self.lr_scheduler.step(epoch)
                self.optimizer.lr = current_lr

            indices = np.random.permutation(n_train)
            X_shuffled = X_train[:, indices]
            y_shuffled = y_train[:, indices]

            for batch_idx in range(n_batches):
                start_idx = batch_idx * batch_size
                end_idx = min(start_idx + batch_size, n_train)

                X_batch = X_shuffled[:, start_idx:end_idx]
                y_batch = y_shuffled[:, start_idx:end_idx]

                logits = self.model.forward(X_batch)
                loss = self.model.compute_loss(logits, y_batch)
                grads = self.model.backward(y_batch)

                self.optimizer.step(self.model.params, grads)

                epoch_loss += loss
                num_batches += 1

            avg_train_loss = epoch_loss / num_batches

            val_logits = self.model.forward(X_val)
            val_loss = self.model.compute_loss(val_logits, y_val)
            val_preds = self.model.predict(X_val)
            val_acc = self._compute_accuracy(val_preds, y_val)

            self.train_losses.append(avg_train_loss)
            self.val_losses.append(val_loss)
            self.val_accuracies.append(val_acc)

            if (epoch + 1) % self.print_every == 0 or epoch == 0:
                lr_info = f", LR: {self.optimizer.lr:.6f}" if self.optimizer.lr else ""
                print(f"Epoch [{epoch+1}/{epochs}] - "
                      f"Train Loss: {avg_train_loss:.4f}, "
                      f"Val Loss: {val_loss:.4f}, "
                      f"Val Acc: {val_acc:.4f}{lr_info}")

            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                self.best_params = {k: v.copy() for k, v in self.model.params.items()}
                if save_path:
                    self.save_model(save_path)

            if self.early_stopping is not None:
                if self.early_stopping(val_acc):
                    print(f"Early stopping triggered at epoch {epoch+1}")
                    break

        if save_path and self.best_params is not None:
            self.save_model(save_path)

        return {
            'train_loss': self.train_losses,
            'val_loss': self.val_losses,
            'val_accuracy': self.val_accuracies,
            'best_val_acc': self.best_val_acc
        }

    def _compute_accuracy(self, predictions: np.ndarray, y_true: np.ndarray) -> float:
        y_labels = np.argmax(y_true, axis=0)
        return np.mean(predictions == y_labels)

    def save_model(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.savez(path, **self.best_params)
        print(f"Model saved to {path} with validation accuracy: {self.best_val_acc:.4f}")

    def load_model(self, path: str):
        data = np.load(path)
        self.model.set_params({key: data[key] for key in data.files})
        print(f"Model loaded from {path}")

    def get_training_history(self) -> Dict[str, List[float]]:
        return {
            'train_loss': self.train_losses,
            'val_loss': self.val_losses,
            'val_accuracy': self.val_accuracies,
            'best_val_acc': self.best_val_acc
        }
