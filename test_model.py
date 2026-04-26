import numpy as np
from src.model import MLPClassifier

print("Testing MLP Model...")

model = MLPClassifier(12288, 256, 10, 'relu', 0.001)
X = np.random.randn(12288, 32).astype(np.float32)
y = np.zeros((10, 32), dtype=np.float32)
y[0, :] = 1

print("Forward pass...")
output = model.forward(X)
print(f"Forward pass output shape: {output.shape}")

print("Computing loss...")
loss = model.compute_loss(output, y)
print(f"Loss: {loss:.4f}")

print("Backward pass...")
grads = model.backward(y)
print(f"Gradients computed for keys: {list(grads.keys())}")

print("\nGradient shapes:")
for key, grad in grads.items():
    print(f"  {key}: {grad.shape}")

print("\nModel test PASSED!")
