from __future__ import annotations
import argparse, json, os
from pathlib import Path
from typing import Any
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms

# The project architecture file is expected at models/breast_models.py.
from models.breast_models import load_breast_models

MODEL_FILES = {
    "resnet50_ivaf": "breast_resnet50_ivaf_stage3_improved_best.pth",
    "densenet121_multiview": "breast_densenet121_multiview_512_best.pth",
    "focal_densenet": "breast_roi_lesion_classifier_best.pth",
}
MODEL_KEYS = {
    "resnet50_ivaf": "r50",
    "densenet121_multiview": "d512",
    "focal_densenet": "roi",
}
SIZES = {"resnet50_ivaf": 224, "densenet121_multiview": 512, "focal_densenet": 256}
CLASS_NAMES = ["BENIGN", "MALIGNANT"]

def get_args(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--data", required=True, help="Test folder with BENIGN/ and MALIGNANT/ subfolders")
    p.add_argument("--model-dir", default="saved_models/breast", help="Folder containing the three breast checkpoints")
    p.add_argument("--out", default="outputs/breast_model_analysis", help="Output folder")
    p.add_argument("--model", choices=list(MODEL_FILES), default=None, help="Optional: analyse only one model")
    return p.parse_args()

def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_models(model_dir, device):
    # The project's load_breast_models() loads the named checkpoints.
    loaded = load_breast_models(Path(model_dir), device)
    return {
        "resnet50_ivaf": loaded.get("r50"),
        "densenet121_multiview": loaded.get("d512"),
        "focal_densenet": loaded.get("roi"),
    }

def image_transform(model_name):
    size = SIZES[model_name]
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

def find_images(data_dir):
    root = Path(data_dir)
    items = []
    for label, class_name in enumerate(CLASS_NAMES):
        folder = root / class_name
        if not folder.is_dir():
            raise FileNotFoundError(
                f"Expected folder {folder}. Dataset must have BENIGN/ and MALIGNANT/ subfolders."
            )
        for path in sorted(folder.rglob("*")):
            if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}:
                items.append((path, label))
    if not items:
        raise RuntimeError("No supported image files found in BENIGN/ and MALIGNANT/ folders.")
    return items

def logits_from_output(output):
    # Dual-view DenseNet returns (fused_logits, cc_logits, mlo_logits).
    if isinstance(output, (tuple, list)):
        return output[0]
    if isinstance(output, dict):
        for key in ("logits", "fused_logits", "output"):
            if key in output:
                return output[key]
        raise ValueError("Could not identify logits in model output dictionary.")
    return output

def forward_model(model_name, model, x):
    # App's single-image workflow supplies the same mammogram as both views
    # for the two dual-view networks. This mirrors that single-image limitation.
    if model_name in ("resnet50_ivaf", "densenet121_multiview"):
        output = model(x, x)
    else:
        output = model(x)
    return logits_from_output(output)

def predict_one(model_name, model, image_path, device):
    img = Image.open(image_path).convert("RGB")
    x = image_transform(model_name)(img).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = forward_model(model_name, model, x)
        probs = torch.softmax(logits, dim=1)[0]
    return int(torch.argmax(probs).item()), probs.detach().cpu().numpy()

def get_selected_models(all_models, selected):
    names = [selected] if selected else list(MODEL_FILES)
    missing = [n for n in names if all_models.get(n) is None]
    if missing:
        raise RuntimeError(f"Model(s) not loaded: {missing}. Check checkpoint names and load_breast_models().")
    return {n: all_models[n] for n in names}

def run_hooks(model, x, model_name, device):
    captured = {}
    handles = []
    # Capture convolutional, pooling, linear and adaptive pooling outputs.
    for name, module in model.named_modules():
        if not name:
            continue
        if isinstance(module, (nn.Conv2d, nn.AdaptiveAvgPool2d, nn.AdaptiveMaxPool2d, nn.Linear)):
            safe = name.replace(".", "_").replace("/", "_")
            def hook(_module, _inputs, output, key=safe):
                value = output[0] if isinstance(output, (tuple, list)) else output
                if torch.is_tensor(value):
                    captured[key] = value.detach().cpu()
            handles.append(module.register_forward_hook(hook))
    with torch.no_grad():
        _ = forward_model(model_name, model, x)
    for h in handles:
        h.remove()
    return captured

def save_tensor_plot(tensor, path, title, max_channels=16):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    arr = tensor
    if arr.ndim == 4:
        arr = arr[0]
    if arr.ndim == 3:
        count = min(arr.shape[0], max_channels)
        cols = 4
        rows = int(np.ceil(count / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(12, 3 * rows))
        axes = np.array(axes).reshape(-1)
        for i in range(len(axes)):
            axes[i].axis("off")
            if i < count:
                a = arr[i].numpy()
                axes[i].imshow(a, cmap="viridis")
                axes[i].set_title(f"Channel {i}")
        fig.suptitle(title)
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)
    else:
        flat = arr.reshape(-1).numpy()
        fig, ax = plt.subplots(figsize=(12, 3))
        ax.plot(flat[:min(len(flat), 512)])
        ax.set_title(title)
        ax.set_xlabel("Feature index")
        ax.set_ylabel("Activation")
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)

def make_sample(data_dir, transform, device):
    items = find_images(data_dir)
    path, label = items[0]
    img = Image.open(path).convert("RGB")
    x = transform(img).unsqueeze(0).to(device)
    return path, label, x

