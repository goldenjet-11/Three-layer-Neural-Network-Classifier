import numpy as np
from src.data_loader import DataLoader, CLASS_NAMES
from src.model import MLPClassifier
import json

dl = DataLoader('EuroSAT_RGB')
dl.load_dataset()
X_train, y_train = dl.get_train()
X_val, y_val = dl.get_val()
X_test, y_test = dl.get_test()

model = MLPClassifier(12288, 256, 10, 'relu', 0.0001)
model_data = np.load('saved_models/best_model.npz')
model.set_params({key: model_data[key] for key in model_data.files})

print("=" * 60)
print("FINAL TRAINING RESULTS SUMMARY")
print("=" * 60)

print("\n1. Dataset Split:")
print(f"   Training samples: {X_train.shape[1]}")
print(f"   Validation samples: {X_val.shape[1]}")
print(f"   Test samples: {X_test.shape[1]}")

train_logits = model.forward(X_train)
train_preds = model.predict(X_train)
train_labels = np.argmax(y_train, axis=0)
train_acc = np.mean(train_preds == train_labels)

val_logits = model.forward(X_val)
val_preds = model.predict(X_val)
val_labels = np.argmax(y_val, axis=0)
val_acc = np.mean(val_preds == val_labels)

test_logits = model.forward(X_test)
test_preds = model.predict(X_test)
test_labels = np.argmax(y_test, axis=0)
test_acc = np.mean(test_preds == test_labels)

print("\n2. Model Performance:")
print(f"   Training Accuracy: {train_acc:.4f}")
print(f"   Validation Accuracy: {val_acc:.4f}")
print(f"   Test Accuracy: {test_acc:.4f}")

train_loss = model.compute_loss(train_logits, y_train)
val_loss = model.compute_loss(val_logits, y_val)
test_loss = model.compute_loss(test_logits, y_test)

print(f"\n3. Loss:")
print(f"   Training Loss: {train_loss:.4f}")
print(f"   Validation Loss: {val_loss:.4f}")
print(f"   Test Loss: {test_loss:.4f}")

print("\n4. Per-Class Performance on Test Set:")

for cls_idx, cls_name in enumerate(CLASS_NAMES):
    cls_mask = (test_labels == cls_idx)
    if np.sum(cls_mask) > 0:
        cls_pred = test_preds[cls_mask]
        tp = np.sum(cls_pred == cls_idx)
        fp = np.sum((test_preds == cls_idx) & ~cls_mask)
        fn = np.sum(cls_mask) - tp

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

        print(f"   {cls_name:<25} P={precision:.4f} R={recall:.4f} F1={f1:.4f} Support={np.sum(cls_mask)}")

results = {
    "training_accuracy": float(train_acc),
    "validation_accuracy": float(val_acc),
    "test_accuracy": float(test_acc),
    "training_loss": float(train_loss),
    "validation_loss": float(val_loss),
    "test_loss": float(test_loss),
    "total_parameters": int(256 * 12288 + 256 + 256 * 256 + 256 + 10 * 256 + 10),
    "hyperparameters": {
        "hidden_dim": 256,
        "learning_rate": 0.01,
        "reg_lambda": 0.0001,
        "activation": "relu",
        "batch_size": 64,
        "epochs": 100
    }
}

with open('results/final_results.json', 'w') as f:
    json.dump(results, f, indent=2)

print("\n" + "=" * 60)
print("Results saved to results/final_results.json")
print("=" * 60)
