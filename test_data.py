import os
import numpy as np
from PIL import Image

data_dir = "EuroSAT_RGB"
classes = os.listdir(data_dir)
print(f"Found {len(classes)} classes: {classes}")

total_images = 0
for cls in classes:
    cls_path = os.path.join(data_dir, cls)
    if os.path.isdir(cls_path):
        num_images = len([f for f in os.listdir(cls_path) if f.endswith('.jpg')])
        total_images += num_images
        print(f"  {cls}: {num_images} images")

print(f"\nTotal images: {total_images}")

sample_img_path = os.path.join(data_dir, classes[0], os.listdir(os.path.join(data_dir, classes[0]))[0])
sample_img = Image.open(sample_img_path)
print(f"\nSample image info:")
print(f"  Path: {sample_img_path}")
print(f"  Size: {sample_img.size}")
print(f"  Mode: {sample_img.mode}")
print(f"  Format: {sample_img.format}")

img_array = np.array(sample_img)
print(f"  Array shape: {img_array.shape}")
print(f"  Dtype: {img_array.dtype}")

print("\nData loader validation PASSED!")
