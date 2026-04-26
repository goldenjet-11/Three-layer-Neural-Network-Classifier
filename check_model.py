import numpy as np

data = np.load('saved_models/best_model.npz')
print("Saved model keys:", list(data.keys()))

print("\nModel parameter shapes:")
for key in data.keys():
    print(f"  {key}: {data[key].shape}")
