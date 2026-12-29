
from pathlib import Path
import json
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn

from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    balanced_accuracy_score,
)

# Paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = PROJECT_ROOT / "saved_models" / "lung" / "resnet18_224_best.pth"

# Original cleaned dataset (not text-removed).
# Confirm this matches the dataset used during training.
DATA_DIR = PROJECT_ROOT / "lung_xray_clean_512" / "lung_xray_clean_512"

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "resnet18_224_analysis"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_SIZE = 224
BATCH_SIZE = 16
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Use the same normalization as training.
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

print("Device:", DEVICE)
print("Dataset:", DATA_DIR)
print("Checkpoint:", MODEL_PATH)

if not DATA_DIR.exists():
    raise FileNotFoundError(f"Dataset not found: {DATA_DIR}")

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Checkpoint not found: {MODEL_PATH}")

test_dir = DATA_DIR / "test"
if not test_dir.exists():
    raise FileNotFoundError(f"Test folder not found: {test_dir}")

transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])

test_ds = datasets.ImageFolder(test_dir, transform=transform)
classes = test_ds.classes

if set(classes) != {"Cancer", "NORMAL"}:
    raise ValueError(f"Unexpected classes: {classes}")

test_loader = DataLoader(
    test_ds,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
)

# Load checkpoint
try:
    checkpoint = torch.load(
        MODEL_PATH, map_location=DEVICE, weights_only=False
    )
except TypeError:
    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)

if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
    state_dict = checkpoint["model_state_dict"]
else:
    state_dict = checkpoint

state_dict = {
    k.removeprefix("module."): v
    for k, v in state_dict.items()
}

model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, len(classes))
model.load_state_dict(state_dict)
model = model.to(DEVICE).eval()

# Evaluate complete test set
y_true, y_pred, y_prob = [], [], []

with torch.inference_mode():
    for images, labels in test_loader:
        images = images.to(DEVICE)
        logits = model(images)
        probs = torch.softmax(logits, dim=1)

        y_true.extend(labels.numpy())
        y_pred.extend(logits.argmax(dim=1).cpu().numpy())
        y_prob.extend(probs.cpu().numpy())

y_true = np.asarray(y_true)
y_pred = np.asarray(y_pred)
y_prob = np.asarray(y_prob)

cancer_idx = classes.index("Cancer")
normal_idx = classes.index("NORMAL")

cm = confusion_matrix(
    y_true, y_pred, labels=list(range(len(classes)))
)

tn = int(cm[normal_idx, normal_idx])
fp = int(cm[normal_idx, cancer_idx])
fn = int(cm[cancer_idx, normal_idx])
tp = int(cm[cancer_idx, cancer_idx])

accuracy = accuracy_score(y_true, y_pred)
precision = precision_score(
    y_true, y_pred, pos_label=cancer_idx, zero_division=0
)
sensitivity = recall_score(
    y_true, y_pred, pos_label=cancer_idx, zero_division=0
)
specificity = tn / (tn + fp) if tn + fp else 0.0
f1 = f1_score(
    y_true, y_pred, pos_label=cancer_idx, zero_division=0
)

try:
    auc = roc_auc_score(
        (y_true == cancer_idx).astype(int), y_prob[:, cancer_idx]
    )
except ValueError:
    auc = None

report = classification_report(
    y_true, y_pred,
    labels=list(range(len(classes))),
    target_names=classes,
    digits=4,
    zero_division=0,
)

(OUTPUT_DIR / "classification_report.txt").write_text(
    "ResNet18 Lung X-ray Classification Report\n"
    f"Test images: {len(test_ds)}\n\n"
    + report
    + f"\nConfusion matrix (true rows, predicted columns):\n{cm}\n",
    encoding="utf-8",
)

metrics = {
    "test_images": len(test_ds),
    "classes": classes,
    "accuracy": float(accuracy),
    "cancer_precision": float(precision),
    "cancer_sensitivity_recall": float(sensitivity),
    "normal_specificity": float(specificity),
    "cancer_f1_score": float(f1),
    "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
    "roc_auc": float(auc) if auc is not None else None,
    "true_positive": tp,
    "true_negative": tn,
    "false_positive": fp,
    "false_negative": fn,
    "confusion_matrix": cm.tolist(),
}

(OUTPUT_DIR / "test_metrics.json").write_text(
    json.dumps(metrics, indent=2), encoding="utf-8"
)

with (OUTPUT_DIR / "classification_report.csv").open(
    "w", newline="", encoding="utf-8"
) as f:
    writer = csv.writer(f)
    writer.writerow(["class", "precision", "recall", "f1_score", "support"])
    from sklearn.metrics import precision_recall_fscore_support
    p, r, fs, supports = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(len(classes))), zero_division=0
    )
    for i, name in enumerate(classes):
        writer.writerow([name, p[i], r[i], fs[i], supports[i]])

# Confusion matrix heatmap
plt.figure(figsize=(7, 6))
sns.heatmap(
    cm, annot=True, fmt="d", cmap="Blues",
    xticklabels=classes, yticklabels=classes
)
plt.xlabel("Predicted class")
plt.ylabel("True class")
plt.title("ResNet18 Test Confusion Matrix")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "confusion_matrix_heatmap.png", dpi=300)
plt.close()

# Hook internal layers for a sample test image
sample_path, sample_label = test_ds.samples[0]
sample_tensor, _ = test_ds[0]
x = sample_tensor.unsqueeze(0).to(DEVICE)

activations = {}
layers = {
    "conv1": model.conv1,
    "layer1": model.layer1,
    "layer2": model.layer2,
    "layer3": model.layer3,
    "layer4": model.layer4,
    "avgpool": model.avgpool,
}

handles = []
for name, layer in layers.items():
    def make_hook(key):
        def hook(_module, _inputs, output):
            activations[key] = output.detach().cpu()
        return hook
    handles.append(layer.register_forward_hook(make_hook(name)))

with torch.inference_mode():
    logits = model(x)
    probabilities = torch.softmax(logits, dim=1)[0].cpu().numpy()

for handle in handles:
    handle.remove()

# Sample image
from PIL import Image
image = Image.open(sample_path).convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE))
plt.figure(figsize=(5, 5))
plt.imshow(image)
plt.title(f"True class: {classes[sample_label]}")
plt.axis("off")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "sample_test_image.png", dpi=250)
plt.close()

# Feature-map grids
for name in ["conv1", "layer1", "layer2", "layer3", "layer4"]:
    maps = activations[name][0]
    n = min(32, maps.shape[0])
    cols = 4
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(12, rows * 2.5))
    axes = np.asarray(axes).reshape(-1)

    for i, ax in enumerate(axes):
        ax.axis("off")
        if i < n:
            arr = maps[i].numpy()
            lo, hi = arr.min(), arr.max()
            if hi > lo:
                arr = (arr - lo) / (hi - lo)
            ax.imshow(arr, cmap="viridis")
            ax.set_title(f"Channel {i}", fontsize=8)

    fig.suptitle(f"ResNet18 {name} Feature Maps")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"{name}_feature_maps.png", dpi=220)
    plt.close(fig)

# Adaptive average pooling output
pooled = activations["avgpool"].flatten(1)[0].numpy()
np.save(OUTPUT_DIR / "avgpool_features.npy", pooled)

plt.figure(figsize=(14, 4))
plt.plot(pooled)
plt.xlabel("Feature index")
plt.ylabel("Activation")
plt.title(f"Adaptive Average Pooling Output ({len(pooled)} features)")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "avgpool_features.png", dpi=250)
plt.close()

details = {
    "sample_image": str(sample_path),
    "true_class": classes[sample_label],
    "predicted_class": classes[int(np.argmax(probabilities))],
    "probabilities": {
        classes[i]: float(probabilities[i]) for i in range(len(classes))
    },
    "activation_shapes": {
        k: list(v.shape) for k, v in activations.items()
    },
    "avgpool_feature_count": int(len(pooled)),
}
(OUTPUT_DIR / "internal_layer_details.json").write_text(
    json.dumps(details, indent=2), encoding="utf-8"
)

print("\nCLASSIFICATION REPORT\n", report)
print("Confusion matrix:\n", cm)
print("\nMETRICS")
for key, value in metrics.items():
    print(f"{key}: {value}")

print("\nSaved outputs to:", OUTPUT_DIR)
for file in sorted(OUTPUT_DIR.iterdir()):
    print(file.name)
