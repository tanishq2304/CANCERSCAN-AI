from pathlib import Path
import csv, json, argparse
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image, UnidentifiedImageError
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

ROOT = Path(__file__).resolve().parent
DEFAULT_CHECKPOINT = ROOT / "saved_models" / "lung" / "chest_xray_validator.pth"
DEFAULT_DATA = ROOT / "datasets" / "external_validator_test"
DEFAULT_OUTPUT = ROOT / "outputs" / "external_validator_test"
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

def load_model(path, device):
    try:
        ckpt = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        ckpt = torch.load(path, map_location=device)
    if not isinstance(ckpt, dict) or "state_dict" not in ckpt:
        raise ValueError("Expected checkpoint dictionary containing state_dict.")
    class_to_idx = ckpt.get("class_to_idx", {"chest_xray": 0, "non_chest_xray": 1})
    image_size = int(ckpt.get("image_size", 224))
    mean = ckpt.get("mean", [0.485, 0.456, 0.406])
    std = ckpt.get("std", [0.229, 0.224, 0.225])
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(class_to_idx))
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    idx_to_class = {int(v): k for k, v in class_to_idx.items()}
    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])
    return model, transform, idx_to_class

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(DEFAULT_DATA))
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    args = parser.parse_args()
    data_dir, checkpoint, out_dir = Path(args.data), Path(args.checkpoint), Path(args.output)
    if not checkpoint.exists():
        raise SystemExit(f"Checkpoint not found: {checkpoint}")
    if not data_dir.exists():
        raise SystemExit(f"External test folder not found: {data_dir}")
    expected = ["chest_xray", "non_chest_xray"]
    missing = [c for c in expected if not (data_dir / c).is_dir()]
    if missing:
        raise SystemExit(f"Missing folders {missing}. Create both class folders first.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, transform, idx_to_class = load_model(checkpoint, device)
    if set(idx_to_class.values()) != set(expected):
        raise SystemExit(f"Unexpected checkpoint classes: {idx_to_class}")
    rows, y_true, y_pred, unreadable = [], [], [], []
    print(f"Device: {device}")
    for true_class in expected:
        files = sorted(p for p in (data_dir / true_class).rglob("*")
                       if p.is_file() and p.suffix.lower() in EXTS)
        print(f"{true_class}: {len(files)} images")
        for path in files:
            try:
                with Image.open(path) as im:
                    tensor = transform(im.convert("RGB")).unsqueeze(0).to(device)
                with torch.inference_mode():
                    probs = torch.softmax(model(tensor), dim=1)[0].cpu().tolist()
                pred_idx = max(range(len(probs)), key=lambda i: probs[i])
                pred_class = idx_to_class[pred_idx]
                chest_idx = next(i for i, name in idx_to_class.items() if name == "chest_xray")
                non_idx = next(i for i, name in idx_to_class.items() if name == "non_chest_xray")
                y_true.append(true_class); y_pred.append(pred_class)
                rows.append({
                    "path": str(path.relative_to(data_dir)),
                    "true_class": true_class,
                    "predicted_class": pred_class,
                    "confidence": round(float(probs[pred_idx]), 6),
                    "chest_xray_probability": round(float(probs[chest_idx]), 6),
                    "non_chest_xray_probability": round(float(probs[non_idx]), 6),
                    "correct": pred_class == true_class
                })
            except (UnidentifiedImageError, OSError, ValueError) as exc:
                unreadable.append({"path": str(path), "error": str(exc)[:250]})
    if not y_true:
        raise SystemExit("No readable labeled images found.")
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "external_predictions.csv").open("w", newline="", encoding="utf-8") as f:
        fields = ["path","true_class","predicted_class","confidence","chest_xray_probability",
                  "non_chest_xray_probability","correct"]
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
    with (out_dir / "unreadable_images.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["path","error"]); w.writeheader(); w.writerows(unreadable)
    labels = expected
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    acc = accuracy_score(y_true, y_pred)
    report = classification_report(y_true, y_pred, labels=labels, target_names=labels, zero_division=0)
    summary = {
        "checkpoint": str(checkpoint), "external_test_folder": str(data_dir),
        "readable_images": len(y_true), "unreadable_images": len(unreadable),
        "accuracy": float(acc), "labels": labels, "confusion_matrix": cm.tolist(),
        "classification_report": classification_report(
            y_true, y_pred, labels=labels, target_names=labels, output_dict=True, zero_division=0
        ),
        "warning": "Only independent, correctly labeled images provide a meaningful external evaluation."
    }
    (out_dir / "external_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "classification_report.txt").write_text(
        f"External accuracy: {acc:.4%}\n\n{report}\n\nConfusion matrix (rows=true, columns=predicted):\n{cm}",
        encoding="utf-8"
    )
    print("\n========== EXTERNAL TEST RESULTS ==========")
    print(f"Images evaluated: {len(y_true)}")
    print(f"Accuracy: {acc:.4%}")
    print(report)
    print("Confusion matrix (rows=true, columns=predicted):")
    print(cm)
    print(f"Reports saved in: {out_dir}")
    print("This is an experimental image-screening check, not clinical validation.")

if __name__ == "__main__":
    main()
