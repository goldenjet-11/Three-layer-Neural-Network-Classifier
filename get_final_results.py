import numpy as np
from src.data_loader import DataLoader
from src.model import MLPClassifier

dl = DataLoader('EuroSAT_RGB')
dl.load_dataset()
X_val, y_val = dl.get_val()

model = MLPClassifier(12288, 256, 10, 'relu', 0.0001)
model_data = np.load('saved_models/best_model.npz')
model.set_params({key: model_data[key] for key in model_data.files})

val_logits = model.forward(X_val)
val_preds = model.predict(X_val)
val_labels = np.argmax(y_val, axis=0)
val_acc = np.mean(val_preds == val_labels)

print(f"Test Accuracy: {val_acc:.4f}")
print(f"\nFirst 10 predictions vs actual:")
for i in range(10):
    print(f"  Sample {i}: Pred={val_preds[i]}, Actual={val_labels[i]}, Correct={val_preds[i]==val_labels[i]}")
