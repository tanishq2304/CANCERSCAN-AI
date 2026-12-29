from pathlib import Path
import copy
import csv
import json
import random
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    precision_recall_fscore_support,
)

# =========================================================
# CONFIG
# =========================================================
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "datasets" / "chest_xray_validator_clean"
SAVE_DIR = ROOT / "saved_models" / "lung"
OUTPUT_DIR = ROOT / "outputs" / "chest_xray_validator"

IMAGE_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 15
HEAD_WARMUP_EPOCHS = 2
LEARNING_RATE_HEAD = 1e-3
LEARNING_RATE_FINE = 1e-4
NUM_WORKERS = 0  # Safe default for Windows
SEED = 42

CHECKPOINT_PATH = SAVE_DIR / "chest_xray_validator.pth"

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_loaders():
    train_dir = DATA_DIR / "train"
    val_dir = DATA_DIR / "val"
    test_dir = DATA_DIR / "test"

    for folder in (train_dir, val_dir, test_dir):
        if not folder.exists():
            raise FileNotFoundError(f"Dataset split not found: {folder}")

    train_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=7),
        transforms.ColorJitter(brightness=0.10, contrast=0.10),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    eval_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    train_ds = datasets.ImageFolder(train_dir, transform=train_transform)
    val_ds = datasets.ImageFolder(val_dir, transform=eval_transform)
    test_ds = datasets.ImageFolder(test_dir, transform=eval_transform)

    expected_classes = ["chest_xray", "non_chest_xray"]
    if train_ds.classes != expected_classes:
        raise ValueError(
            f"Unexpected class folders: {train_ds.classes}. "
            f"Expected exactly: {expected_classes}"
        )

    if val_ds.classes != train_ds.classes or test_ds.classes != train_ds.classes:
        raise ValueError("Train/val/test class folder order does not match.")

    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=NUM_WORKERS, pin_memory=(DEVICE.type == "cuda")
    )
    val_loader = DataLoader(
        val_ds, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=(DEVICE.type == "cuda")
    )
    test_loader = DataLoader(
        test_ds, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=(DEVICE.type == "cuda")
    )

    return train_ds, val_ds, test_ds, train_loader, val_loader, test_loader


def build_model(num_classes):
    # ImageNet pretrained ResNet18 transfer learning.
    try:
        weights = models.ResNet18_Weights.DEFAULT
        model = models.resnet18(weights=weights)
        print("Loaded ImageNet pretrained ResNet18 weights.")
    except Exception as exc:
        raise RuntimeError(
            "Could not load ImageNet pretrained weights. Check internet "
            "connection and rerun. For this experiment, pretrained weights "
            "are required; do not silently train from random initialization."
        ) from exc

    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model


def run_epoch(model, loader, criterion, optimizer=None):
    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    all_labels = []
    all_preds = []

    context = torch.enable_grad if training else torch.no_grad
    with context():
        for images, labels in loader:
            images = images.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True)

            if training:
                optimizer.zero_grad(set_to_none=True)

            logits = model(images)
            loss = criterion(logits, labels)

            if training:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * images.size(0)
            preds = torch.argmax(logits, dim=1)

            all_labels.extend(labels.detach().cpu().numpy().tolist())
            all_preds.extend(preds.detach().cpu().numpy().tolist())

    average_loss = total_loss / len(loader.dataset)
    accuracy = accuracy_score(all_labels, all_preds)

    return average_loss, accuracy, all_labels, all_preds


def save_history(history):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = OUTPUT_DIR / "training_history.csv"

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)

    epochs = [row["epoch"] for row in history]

    plt.figure()
    plt.plot(epochs, [row["train_loss"] for row in history], label="Train loss")
    plt.plot(epochs, [row["val_loss"] for row in history], label="Validation loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Chest X-ray Validator Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "loss_curve.png", dpi=160)
    plt.close()

    plt.figure()
    plt.plot(epochs, [row["train_accuracy"] for row in history], label="Train accuracy")
    plt.plot(epochs, [row["val_accuracy"] for row in history], label="Validation accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Chest X-ray Validator Accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "accuracy_curve.png", dpi=160)
    plt.close()


def main():
    if not DATA_DIR.exists():
        raise FileNotFoundError(
            f"Prepared dataset not found: {DATA_DIR}\n"
            "Run prepare_chest_xray_validator_v2.py first."
        )

    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    (train_ds, val_ds, test_ds,
     train_loader, val_loader, test_loader) = make_loaders()

    class_names = train_ds.classes
    print(f"Device: {DEVICE}")
    if DEVICE.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Classes (ImageFolder index order): {class_names}")
    print(f"Class mapping: {train_ds.class_to_idx}")
    print(
        f"Images — train: {len(train_ds)}, "
        f"validation: {len(val_ds)}, test: {len(test_ds)}"
    )

    model = build_model(num_classes=len(class_names)).to(DEVICE)
    criterion = nn.CrossEntropyLoss()

    # Stage 1: train only the newly initialized classification head.
    for param in model.parameters():
        param.requires_grad = False
    for param in model.fc.parameters():
        param.requires_grad = True

    optimizer = torch.optim.AdamW(
        model.fc.parameters(), lr=LEARNING_RATE_HEAD, weight_decay=1e-4
    )

    history = []
    best_val_accuracy = -1.0
    best_state = None
    best_epoch = 0

    for epoch in range(1, EPOCHS + 1):
        start_time = time.time()

        # Stage 2: unfreeze layer4 and the head after warmup.
        if epoch == HEAD_WARMUP_EPOCHS + 1:
            for param in model.layer4.parameters():
                param.requires_grad = True

            optimizer = torch.optim.AdamW(
                [
                    {"params": model.layer4.parameters(), "lr": LEARNING_RATE_FINE},
                    {"params": model.fc.parameters(), "lr": LEARNING_RATE_FINE},
                ],
                weight_decay=1e-4,
            )
            print("\nUnfroze ResNet18 layer4 and classifier head.")

        train_loss, train_acc, _, _ = run_epoch(
            model, train_loader, criterion, optimizer
        )
        val_loss, val_acc, _, _ = run_epoch(
            model, val_loader, criterion
        )

        elapsed = time.time() - start_time
        row = {
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "train_accuracy": round(train_acc, 6),
            "val_loss": round(val_loss, 6),
            "val_accuracy": round(val_acc, 6),
            "seconds": round(elapsed, 2),
        }
        history.append(row)

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"Train loss {train_loss:.4f} acc {train_acc:.4f} | "
            f"Val loss {val_loss:.4f} acc {val_acc:.4f} | "
            f"{elapsed:.1f}s"
        )

        if val_acc > best_val_accuracy:
            best_val_accuracy = val_acc
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())

            torch.save(
                {
                    "architecture": "resnet18",
                    "state_dict": best_state,
                    "class_names": class_names,
                    "class_to_idx": train_ds.class_to_idx,
                    "image_size": IMAGE_SIZE,
                    "mean": [0.485, 0.456, 0.406],
                    "std": [0.229, 0.224, 0.225],
                    "best_val_accuracy": best_val_accuracy,
                    "best_epoch": best_epoch,
                },
                CHECKPOINT_PATH,
            )

    save_history(history)

    if best_state is None:
        raise RuntimeError("Training did not produce a valid best checkpoint.")

    # Final test evaluation only once after model selection.
    model.load_state_dict(best_state)
    test_loss, test_acc, y_true, y_pred = run_epoch(
        model, test_loader, criterion
    )

    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(class_names))),
        target_names=class_names,
        digits=4,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))

    print("\n========== FINAL TEST RESULTS ==========")
    print(f"Best epoch: {best_epoch}")
    print(f"Best validation accuracy: {best_val_accuracy:.4f}")
    print(f"Test loss: {test_loss:.4f}")
    print(f"Test accuracy: {test_acc:.4f}")
    print("\nClassification report:\n")
    print(report)

    report_path = OUTPUT_DIR / "classification_report.txt"
    report_path.write_text(
        f"Best epoch: {best_epoch}\n"
        f"Best validation accuracy: {best_val_accuracy:.6f}\n"
        f"Test loss: {test_loss:.6f}\n"
        f"Test accuracy: {test_acc:.6f}\n\n"
        f"Class mapping: {train_ds.class_to_idx}\n\n"
        f"{report}",
        encoding="utf-8",
    )

    fig, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=class_names
    ).plot(ax=ax, values_format="d", colorbar=False)
    ax.set_title("Chest X-ray Validator — Test Confusion Matrix")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=160)
    plt.close(fig)

    metrics = {
        "best_epoch": best_epoch,
        "best_validation_accuracy": best_val_accuracy,
        "test_loss": test_loss,
        "test_accuracy": test_acc,
        "class_names": class_names,
        "class_to_idx": train_ds.class_to_idx,
        "checkpoint": str(CHECKPOINT_PATH),
    }
    (OUTPUT_DIR / "test_metrics.json").write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )

    print("\nSaved checkpoint:", CHECKPOINT_PATH)
    print("Saved reports and plots:", OUTPUT_DIR)
    print(
        "\nIMPORTANT: This validator has only been trained against "
        "Imagenette natural photographs as negatives. It is not yet validated "
        "for rejecting other medical images, screenshots, documents, or "
        "all possible non-X-ray inputs."
    )


if __name__ == "__main__":
    main()
