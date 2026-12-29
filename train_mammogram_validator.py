r"""
Fresh binary mammogram image-type validator.

Classes:
  1 = mammogram
  0 = non_mammogram

This model checks image type only. It does NOT detect cancer.

Example (PowerShell):
python train_mammogram_validator.py `
  --mammogram-dir "C:\path\to\your\mammogram_images" `
  --non-mammogram-dir "C:\Users\tanis\OneDrive\Desktop\random image" `
  --output-dir ".\breast_validator_data" `
  --epochs 15 --batch-size 8 --image-size 224

The script:
- discovers JPG/JPEG/PNG/BMP/TIF/TIFF/WEBP images recursively
- creates reproducible train/val/test splits (70/15/15)
- trains ResNet18
- selects the classification threshold on validation data
- evaluates test data once and saves report, confusion matrix, ROC and history
- saves the best checkpoint under output_dir/models/

Note: Splits are image-level. If multiple images belong to the same patient/exam,
use patient/exam IDs to create grouped splits before treating test results as
independent evidence. Do not use these metrics as clinical validation.
"""

import argparse
import csv
import json
import random
import shutil
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, classification_report,
    confusion_matrix, roc_auc_score, roc_curve
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
CLASS_NAMES = ["mammogram", "non_mammogram"]


def parse_args():
    p = argparse.ArgumentParser(description="Train a mammogram vs non-mammogram validator")
    p.add_argument("--mammogram-dir", required=True, help="Folder containing your mammogram images")
    p.add_argument("--non-mammogram-dir", default=r"C:\Users\tanis\OneDrive\Desktop\random image",
                   help="Folder containing negative/non-mammogram images")
    p.add_argument("--output-dir", default="breast_validator_data")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--rebuild-splits", action="store_true",
                   help="Recreate split folders even if they already exist")
    return p.parse_args()


def list_images(folder):
    root = Path(folder).expanduser()
    if not root.exists():
        raise FileNotFoundError(f"Folder does not exist: {root}")
    files = [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    # Validate that files can be opened; skip unreadable/corrupt files.
    valid = []
    bad = 0
    for f in files:
        try:
            with Image.open(f) as im:
                im.verify()
            valid.append(f)
        except Exception:
            bad += 1
    print(f"{root}: {len(valid)} readable images; skipped {bad} unreadable files")
    return valid


def split_items(items, seed):
    if len(items) < 3:
        raise ValueError("Each class needs at least 3 readable images for train/val/test.")
    train, temp = train_test_split(items, test_size=0.30, random_state=seed)
    val, test = train_test_split(temp, test_size=0.50, random_state=seed)
    return {"train": train, "val": val, "test": test}


def prepare_splits(mammo_dir, non_dir, out_dir, seed, rebuild):
    split_root = out_dir / "dataset"
    marker = split_root / "split_manifest.csv"
    expected = [split_root / s / c for s in ("train", "val", "test") for c in CLASS_NAMES]
    if marker.exists() and all(p.exists() for p in expected) and not rebuild:
        print(f"Using existing split folders: {split_root}")
        return split_root

    mammo = list_images(mammo_dir)
    non = list_images(non_dir)
    if not mammo or not non:
        raise ValueError("Both classes must contain readable images.")

    mammo_splits = split_items(mammo, seed)
    non_splits = split_items(non, seed)

    if split_root.exists():
        shutil.rmtree(split_root)
    for split in ("train", "val", "test"):
        for cls in CLASS_NAMES:
            (split_root / split / cls).mkdir(parents=True, exist_ok=True)

    rows = []
    for split, paths in mammo_splits.items():
        for i, src in enumerate(paths):
            dst = split_root / split / "mammogram" / f"mammo_{i:07d}{src.suffix.lower()}"
            shutil.copy2(src, dst)
            rows.append([split, "mammogram", str(src), str(dst)])
    for split, paths in non_splits.items():
        for i, src in enumerate(paths):
            dst = split_root / split / "non_mammogram" / f"non_{i:07d}{src.suffix.lower()}"
            shutil.copy2(src, dst)
            rows.append([split, "non_mammogram", str(src), str(dst)])

    with marker.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["split", "class", "source_path", "copied_path"])
        writer.writerows(rows)

    print("\nPrepared dataset:")
    for split in ("train", "val", "test"):
        a = len(list((split_root / split / "mammogram").glob("*")))
        b = len(list((split_root / split / "non_mammogram").glob("*")))
        print(f"  {split:5s}: mammogram={a}, non_mammogram={b}, total={a+b}")
    print(f"Manifest: {marker}")
    return split_root


def build_model():
    # No pretrained download: works offline and avoids weight-download/version issues.
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 2)
    return model


def run_epoch(model, loader, criterion, optimizer, device, scaler=None, train=False):
    model.train(train)
    total_loss = 0.0
    y_true, y_prob = [], []
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        if train:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(train):
            with torch.amp.autocast(device_type="cuda", enabled=(device.type == "cuda")):
                logits = model(images)
                loss = criterion(logits, labels)
            if train:
                if scaler is not None and device.type == "cuda":
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

        total_loss += loss.item() * labels.size(0)
        probs = torch.softmax(logits.detach(), dim=1)[:, 1]
        y_prob.extend(probs.cpu().numpy().tolist())
        y_true.extend(labels.detach().cpu().numpy().tolist())

    avg_loss = total_loss / max(1, len(loader.dataset))
    pred = (np.array(y_prob) >= 0.5).astype(int)
    acc = accuracy_score(y_true, pred)
    return avg_loss, acc, np.asarray(y_true), np.asarray(y_prob)


def save_training_plots(history, out_dir):
    epochs = range(1, len(history["train_loss"]) + 1)
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history["train_loss"], label="Train loss")
    plt.plot(epochs, history["val_loss"], label="Validation loss")
    plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.title("Training and Validation Loss")
    plt.legend(); plt.tight_layout()
    plt.savefig(out_dir / "loss_curve.png", dpi=160); plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history["train_accuracy"], label="Train accuracy")
    plt.plot(epochs, history["val_accuracy"], label="Validation accuracy")
    plt.xlabel("Epoch"); plt.ylabel("Accuracy"); plt.title("Training and Validation Accuracy")
    plt.legend(); plt.tight_layout()
    plt.savefig(out_dir / "accuracy_curve.png", dpi=160); plt.close()


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "models").mkdir(exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Python/PyTorch training device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    split_root = prepare_splits(
        args.mammogram_dir, args.non_mammogram_dir, out_dir, args.seed, args.rebuild_splits
    )

    train_tf = transforms.Compose([
        transforms.Resize((args.image_size, args.image_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=5),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.25, 0.25, 0.25]),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((args.image_size, args.image_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.25, 0.25, 0.25]),
    ])

    train_ds = datasets.ImageFolder(split_root / "train", transform=train_tf)
    val_ds = datasets.ImageFolder(split_root / "val", transform=eval_tf)
    test_ds = datasets.ImageFolder(split_root / "test", transform=eval_tf)

    if set(train_ds.classes) != {"mammogram", "non_mammogram"}:
        raise RuntimeError(
            f"Unexpected classes found: {train_ds.classes}"
        )

    class_names = train_ds.classes
    pin = device.type == "cuda"
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.workers, pin_memory=pin)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.workers, pin_memory=pin)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.workers, pin_memory=pin)

    counts = np.bincount(train_ds.targets, minlength=2)
    weights = counts.sum() / (2.0 * np.maximum(counts, 1))
    class_weights = torch.tensor(weights, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    model = build_model().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", patience=2, factor=0.5)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    print(f"\nClasses: {train_ds.classes}")
    print(f"Images: train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)}")
    print(f"Batch size={args.batch_size}, image size={args.image_size}, epochs={args.epochs}")
    print("Starting training...\n")

    history = {"train_loss": [], "val_loss": [], "train_accuracy": [], "val_accuracy": []}
    best_score = -1.0
    best_epoch = 0
    no_improve = 0
    best_path = out_dir / "models" / "mammogram_validator_resnet18.pth"

    for epoch in range(1, args.epochs + 1):
        start = time.time()
        tr_loss, tr_acc, _, _ = run_epoch(model, train_loader, criterion, optimizer, device, scaler, True)
        va_loss, va_acc, yv, pv = run_epoch(model, val_loader, criterion, None, device, None, False)
        va_pred = (pv >= 0.5).astype(int)
        va_bal = balanced_accuracy_score(yv, va_pred)
        scheduler.step(va_bal)

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(va_loss)
        history["train_accuracy"].append(tr_acc)
        history["val_accuracy"].append(va_acc)

        elapsed = time.time() - start
        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"train_loss={tr_loss:.4f} train_acc={tr_acc:.4f} | "
            f"val_loss={va_loss:.4f} val_acc={va_acc:.4f} "
            f"val_bal_acc={va_bal:.4f} | {elapsed:.1f}s",
            flush=True
        )

        if va_bal > best_score:
            best_score = va_bal
            best_epoch = epoch
            no_improve = 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "class_names": CLASS_NAMES,
                "image_size": args.image_size,
                "mean": [0.5, 0.5, 0.5],
                "std": [0.25, 0.25, 0.25],
                "best_epoch": best_epoch,
                "val_balanced_accuracy": float(best_score),
            }, best_path)
        else:
            no_improve += 1
            if no_improve >= args.patience:
                print(f"Early stopping: no validation improvement for {args.patience} epochs.")
                break

    with (out_dir / "training_history.json").open("w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    save_training_plots(history, out_dir)

    print(f"\nBest checkpoint: {best_path} (epoch {best_epoch}, val balanced accuracy={best_score:.4f})")

    # Load best model and select threshold using validation set only.
    ckpt = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    _, _, yv, pv = run_epoch(model, val_loader, criterion, None, device, None, False)
    thresholds = np.arange(0.20, 0.901, 0.01)
    threshold_scores = [(balanced_accuracy_score(yv, (pv >= t).astype(int)), t) for t in thresholds]
    val_bal, chosen_threshold = max(threshold_scores, key=lambda x: x[0])

    # Final test evaluation (threshold fixed from validation).
    _, _, yt, pt = run_epoch(model, test_loader, criterion, None, device, None, False)
    pred = (pt >= chosen_threshold).astype(int)
    cm = confusion_matrix(yt, pred, labels=[0, 1])
    report = classification_report(yt, pred, labels=[0, 1], target_names=CLASS_NAMES,
                                   output_dict=True, zero_division=0)
    accuracy = accuracy_score(yt, pred)
    balanced_acc = balanced_accuracy_score(yt, pred)
    try:
        auc = roc_auc_score(yt, pt)
    except ValueError:
        auc = None

    ckpt.update({
        "accept_threshold": float(chosen_threshold),
        "val_balanced_accuracy_at_threshold": float(val_bal),
        "test_accuracy": float(accuracy),
        "test_balanced_accuracy": float(balanced_acc),
        "test_roc_auc": float(auc) if auc is not None else None,
        "confusion_matrix": cm.tolist(),
    })
    torch.save(ckpt, best_path)

    with (out_dir / "test_metrics.json").open("w", encoding="utf-8") as f:
        json.dump({
            "class_names": CLASS_NAMES,
            "best_epoch": best_epoch,
            "accept_threshold": float(chosen_threshold),
            "test_accuracy": float(accuracy),
            "test_balanced_accuracy": float(balanced_acc),
            "test_roc_auc": float(auc) if auc is not None else None,
            "confusion_matrix": cm.tolist(),
            "classification_report": report,
        }, f, indent=2)

    with (out_dir / "classification_report.txt").open("w", encoding="utf-8") as f:
        f.write(classification_report(yt, pred, labels=[0, 1],
                                      target_names=CLASS_NAMES, zero_division=0))

    plt.figure(figsize=(6, 5))
    plt.imshow(cm, interpolation="nearest")
    plt.title("Test Confusion Matrix")
    plt.colorbar()
    plt.xticks([0, 1], CLASS_NAMES, rotation=15)
    plt.yticks([0, 1], CLASS_NAMES)
    plt.xlabel("Predicted label"); plt.ylabel("True label")
    for i in range(2):
        for j in range(2):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center")
    plt.tight_layout()
    plt.savefig(out_dir / "confusion_matrix.png", dpi=160)
    plt.close()

    if auc is not None:
        fpr, tpr, _ = roc_curve(yt, pt)
        plt.figure(figsize=(6, 5))
        plt.plot(fpr, tpr, label=f"ROC-AUC = {auc:.4f}")
        plt.plot([0, 1], [0, 1], linestyle="--")
        plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
        plt.title("Test ROC Curve"); plt.legend(); plt.tight_layout()
        plt.savefig(out_dir / "roc_curve.png", dpi=160)
        plt.close()

    print("\n===== FINAL TEST RESULTS =====")
    print(f"Best epoch: {best_epoch}")
    print(f"Validation-selected threshold: {chosen_threshold:.2f}")
    print(f"Test accuracy: {accuracy:.4f}")
    print(f"Test balanced accuracy: {balanced_acc:.4f}")
    print(f"Test ROC-AUC: {auc if auc is not None else 'N/A'}")
    print("\nConfusion matrix [non_mammogram, mammogram]:")
    print(cm)
    print("\nClassification report:")
    print(classification_report(yt, pred, labels=[0, 1],
                                target_names=CLASS_NAMES, zero_division=0))
    print(f"\nSaved outputs in: {out_dir.resolve()}")
    print("Reminder: research/engineering image-type filter only; not clinically validated.")


if __name__ == "__main__":
    main()
