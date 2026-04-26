import os
import numpy as np
from PIL import Image
from typing import Tuple, Dict, List

CLASS_NAMES = [
    'AnnualCrop', 'Forest', 'HerbaceousVegetation', 'Highway', 'Industrial',
    'Pasture', 'PermanentCrop', 'Residential', 'River', 'SeaLake'
]

CLASS_TO_IDX = {name: idx for idx, name in enumerate(CLASS_NAMES)}

class DataLoader:
    def __init__(
        self,
        data_dir: str,
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
        shuffle: bool = True
    ):
        self.data_dir = data_dir
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.shuffle = shuffle

        self.X_train = None
        self.y_train = None
        self.X_val = None
        self.y_val = None
        self.X_test = None
        self.y_test = None
        self.mean = None
        self.std = None

    def load_dataset(self) -> None:
        all_images = []
        all_labels = []

        for class_name in CLASS_NAMES:
            class_dir = os.path.join(self.data_dir, class_name)
            if not os.path.isdir(class_dir):
                continue

            class_idx = CLASS_TO_IDX[class_name]
            for img_name in os.listdir(class_dir):
                if img_name.lower().endswith(('.jpg', '.jpeg', '.png')):
                    img_path = os.path.join(class_dir, img_name)
                    img = Image.open(img_path).convert('RGB')
                    img_array = np.array(img, dtype=np.float32)
                    all_images.append(img_array)
                    all_labels.append(class_idx)

        all_images = np.array(all_images)
        all_labels = np.array(all_labels)

        indices = np.arange(len(all_images))
        if self.shuffle:
            np.random.seed(42)
            np.random.shuffle(indices)

        n_samples = len(all_images)
        n_train = int(n_samples * self.train_ratio)
        n_val = int(n_samples * self.val_ratio)

        train_indices = indices[:n_train]
        val_indices = indices[n_train:n_train + n_val]
        test_indices = indices[n_train + n_val:]

        X_train_raw = all_images[train_indices]
        y_train = all_labels[train_indices]

        X_val_raw = all_images[val_indices]
        y_val = all_labels[val_indices]

        X_test_raw = all_images[test_indices]
        y_test = all_labels[test_indices]

        self.mean = np.mean(X_train_raw, axis=(0, 1, 2), keepdims=True)
        self.std = np.std(X_train_raw, axis=(0, 1, 2), keepdims=True)

        self.X_train = self._preprocess(X_train_raw)
        self.X_val = self._preprocess(X_val_raw)
        self.X_test = self._preprocess(X_test_raw)

        self.y_train = self._to_one_hot(y_train)
        self.y_val = self._to_one_hot(y_val)
        self.y_test = self._to_one_hot(y_test)

    def _preprocess(self, images: np.ndarray) -> np.ndarray:
        normalized = (images - self.mean) / (self.std + 1e-8)
        return normalized.reshape(images.shape[0], -1).T

    def _to_one_hot(self, labels: np.ndarray) -> np.ndarray:
        n_samples = len(labels)
        one_hot = np.zeros((n_samples, len(CLASS_NAMES)))
        one_hot[np.arange(n_samples), labels] = 1
        return one_hot.T

    def get_train(self) -> Tuple[np.ndarray, np.ndarray]:
        return self.X_train, self.y_train

    def get_val(self) -> Tuple[np.ndarray, np.ndarray]:
        return self.X_val, self.y_val

    def get_test(self) -> Tuple[np.ndarray, np.ndarray]:
        return self.X_test, self.y_test

    def get_batch(
        self,
        X: np.ndarray,
        y: np.ndarray,
        batch_size: int,
        shuffle: bool = True
    ):
        n_samples = X.shape[1]
        indices = np.arange(n_samples)
        if shuffle:
            np.random.shuffle(indices)

        for start in range(0, n_samples, batch_size):
            end = min(start + batch_size, n_samples)
            batch_indices = indices[start:end]
            yield X[:, batch_indices], y[:, batch_indices]

    def get_dataset_info(self) -> Dict:
        return {
            'num_classes': len(CLASS_NAMES),
            'class_names': CLASS_NAMES,
            'input_dim': 64 * 64 * 3,
            'train_size': self.X_train.shape[1] if self.X_train is not None else 0,
            'val_size': self.X_val.shape[1] if self.X_val is not None else 0,
            'test_size': self.X_test.shape[1] if self.X_test is not None else 0,
            'mean': self.mean,
            'std': self.std
        }
