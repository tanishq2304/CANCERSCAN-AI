import os
import random
from PIL import Image
import matplotlib.pyplot as plt

ROOT = r"C:\Users\tanis\Downloads\chest_xray\chest_xray\train\Cancer"

images = [
    os.path.join(ROOT, f)
    for f in os.listdir(ROOT)
    if f.lower().endswith((".jpg", ".jpeg", ".png"))
]

selected = random.sample(images, min(12, len(images)))

fig, axes = plt.subplots(3, 4, figsize=(14, 10))

for ax, path in zip(axes.flat, selected):
    img = Image.open(path).convert("RGB")
    ax.imshow(img, cmap="gray")
    ax.set_title(os.path.basename(path), fontsize=8)
    ax.axis("off")

plt.tight_layout()
plt.show()
