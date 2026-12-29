"""Mammogram-vs-non-mammogram image validator for CancerScan AI.
Checkpoint is produced by train_breast_validator.py.
"""
from pathlib import Path
import torch
import torch.nn as nn
from torchvision import models, transforms

DEFAULT_MEAN = [0.5]
DEFAULT_STD = [0.25]


def build_model(num_classes=2):
    model = models.resnet18(weights=None)
    old = model.conv1
    model.conv1 = nn.Conv2d(1, old.out_channels, kernel_size=old.kernel_size,
                            stride=old.stride, padding=old.padding, bias=False)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def load_breast_image_validator(checkpoint_path, device=None):
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"Breast image validator checkpoint not found: {path}")
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(path, map_location=device, weights_only=True)
    if not isinstance(ckpt, dict) or "model_state_dict" not in ckpt:
        raise ValueError("Unsupported mammogram validator checkpoint format.")
    classes = list(ckpt.get("class_names", ["non_mammogram", "mammogram"]))
    if classes != ["non_mammogram", "mammogram"]:
        raise ValueError(f"Unexpected class order {classes}; expected non_mammogram, mammogram")
    model = build_model(len(classes)).to(device)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()
    size = int(ckpt.get("image_size", 512))
    mean = ckpt.get("mean", DEFAULT_MEAN)
    std = ckpt.get("std", DEFAULT_STD)
    preprocessing = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    threshold = float(ckpt.get("accept_threshold", 0.85))
    return model, device, classes, size, preprocessing, threshold


def validate_mammogram(image, model, device, classes, preprocessing, threshold):
    x = preprocessing(image.convert("RGB")).unsqueeze(0).to(device)
    with torch.inference_mode():
        probs = torch.softmax(model(x), dim=1)[0].detach().cpu().tolist()
    scores = dict(zip(classes, map(float, probs)))
    score = scores.get("mammogram", 0.0)
    accepted = score >= float(threshold)
    return {"accepted": accepted, "mammogram_score": score,
            "non_mammogram_score": scores.get("non_mammogram", 0.0),
            "threshold": float(threshold), "scores": scores}
