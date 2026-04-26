import numpy as np
from typing import Dict, Tuple, List, Optional
from .model import MLPClassifier
from .data_loader import CLASS_NAMES

class Evaluator:
    def __init__(self, model: MLPClassifier):
        self.model = model
        self.confusion_matrix = None
        self.classification_report = None
        self.error_samples = None

    def evaluate(
        self,
        X_test: np.ndarray,
        y_test: np.ndarray
    ) -> Dict:
        predictions = self.model.predict(X_test)
        y_labels = np.argmax(y_test, axis=0)

        accuracy = np.mean(predictions == y_labels)

        self.confusion_matrix = self._compute_confusion_matrix(predictions, y_labels)
        self.classification_report = self._compute_classification_report(
            predictions, y_labels
        )
        self.error_samples = self._collect_error_samples(
            predictions, y_labels, X_test
        )

        results = {
            'accuracy': accuracy,
            'confusion_matrix': self.confusion_matrix,
            'classification_report': self.classification_report,
            'error_samples': self.error_samples
        }

        return results

    def _compute_confusion_matrix(
        self,
        predictions: np.ndarray,
        y_true: np.ndarray
    ) -> np.ndarray:
        num_classes = len(CLASS_NAMES)
        cm = np.zeros((num_classes, num_classes), dtype=int)

        for pred, true in zip(predictions, y_true):
            cm[true, pred] += 1

        return cm

    def _compute_classification_report(
        self,
        predictions: np.ndarray,
        y_true: np.ndarray
    ) -> Dict:
        num_classes = len(CLASS_NAMES)
        report = {}

        for cls_idx in range(num_classes):
            cls_mask = (y_true == cls_idx)
            cls_total = np.sum(cls_mask)

            if cls_total == 0:
                continue

            cls_pred = predictions[cls_mask]
            tp = np.sum(cls_pred == cls_idx)
            fp = np.sum((predictions == cls_idx) & (y_true != cls_idx))
            fn = cls_total - tp

            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

            report[CLASS_NAMES[cls_idx]] = {
                'precision': precision,
                'recall': recall,
                'f1-score': f1,
                'support': cls_total
            }

        return report

    def _collect_error_samples(
        self,
        predictions: np.ndarray,
        y_true: np.ndarray,
        X_test: np.ndarray,
        max_errors: int = 20
    ) -> List[Dict]:
        error_mask = (predictions != y_true)
        error_indices = np.where(error_mask)[0]

        if len(error_indices) == 0:
            return []

        selected_indices = error_indices[:min(max_errors, len(error_indices))]

        error_samples = []
        for idx in selected_indices:
            error_samples.append({
                'index': int(idx),
                'true_label': CLASS_NAMES[y_true[idx]],
                'predicted_label': CLASS_NAMES[predictions[idx]],
                'image': X_test[:, idx].reshape(64, 64, 3)
            })

        return error_samples

    def print_results(self):
        print("\n" + "=" * 60)
        print("EVALUATION RESULTS")
        print("=" * 60)

        print(f"\nTest Accuracy: {self.confusion_matrix.trace() / self.confusion_matrix.sum():.4f}")

        print("\n" + "-" * 60)
        print("CONFUSION MATRIX")
        print("-" * 60)
        print(f"{'':>20}", end="")
        for name in CLASS_NAMES:
            print(f"{name[:8]:>8}", end="")
        print()
        for i, name in enumerate(CLASS_NAMES):
            print(f"{name[:20]:>20}", end="")
            for j in range(len(CLASS_NAMES)):
                print(f"{self.confusion_matrix[i, j]:>8}", end="")
            print()

        print("\n" + "-" * 60)
        print("CLASSIFICATION REPORT")
        print("-" * 60)
        print(f"{'Class':<25} {'Precision':>10} {'Recall':>10} {'F1-Score':>10} {'Support':>10}")
        print("-" * 60)

        for cls_name, metrics in self.classification_report.items():
            print(f"{cls_name:<25} "
                  f"{metrics['precision']:>10.4f} "
                  f"{metrics['recall']:>10.4f} "
                  f"{metrics['f1-score']:>10.4f} "
                  f"{metrics['support']:>10}")

        print("\n" + "-" * 60)
        print(f"Total Errors: {len(self.error_samples)}")
        print("-" * 60)

        if len(self.error_samples) > 0:
            print("\nSample Errors (first 5):")
            for i, sample in enumerate(self.error_samples[:5]):
                print(f"  [{i+1}] True: {sample['true_label']:<20} "
                      f"Predicted: {sample['predicted_label']}")

        print("=" * 60 + "\n")

    def get_accuracy(self) -> float:
        if self.confusion_matrix is None:
            return 0.0
        return self.confusion_matrix.trace() / self.confusion_matrix.sum()
