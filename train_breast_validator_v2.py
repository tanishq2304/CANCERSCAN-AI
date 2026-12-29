"""
Train CancerScan AI's mammogram-vs-non-mammogram validator.

Expected data:
datasets/breast_image_validator/{train,val,test}/
    mammogram/
    non_mammogram/

Run from project root:
    python train_breast_validator_v2.py --epochs 15 --batch-size 8 --image-size 512

Checkpoint is compatible with breast_image_validator.py:
    saved_models/breast_image_validator.pth

Class order is fixed to ["non_mammogram", "mammogram"] to match the
inference loader, regardless of ImageFolder's alphabetical ordering.
"""

import argparse
import copy
import json
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    balanced_accuracy_score,
    accuracy_score,
    precision_recall_fscore_support,
)

CLASSES = ["non_mammogram", "mammogram"]
MEAN = [0.5]
STD = [0.25]


def build_model(pretrained=True):
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)
    old_conv = model.conv1
    new_conv = nn.Conv2d(
        1, old_conv.out_channels,
        kernel_size=old_conv.kernel_size,
        stride=old_conv.stride,
        padding=old_conv.padding,
        bias=False,
    )
    if pretrained:
        with torch.no_grad():
            new_conv.weight.copy_(old_conv.weight.mean(dim=1, keepdim=True))
    model.conv1 = new_conv
    model.fc = nn.Linear(model.fc.in_features, 2)
    return model


def make_dataset(root, split, image_size, training):
    transform_list = [
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((image_size, image_size)),
    ]
    if training:
        transform_list += [
            transforms.RandomRotation(5),
            transforms.RandomHorizontalFlip(p=0.5),
        ]
    transform_list += [
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ]
    ds = datasets.ImageFolder(root / split, transform=transforms.Compose(transform_list))

    required = {"mammogram", "non_mammogram"}
    if set(ds.classes) != required:
        raise ValueError(
            f"{split} folders found: {ds.classes}; expected exactly "
            f"{sorted(required)} under {root / split}"
        )

    # ImageFolder sorts alphabetically, which is not the checkpoint's required
    # order. Remap every target to: non_mammogram=0, mammogram=1.
    old_to_new = {
        ds.class_to_idx["non_mammogram"]: 0,
        ds.class_to_idx["mammogram"]: 1,
    }
    ds.samples = [(path, old_to_new[label]) for path, label in ds.samples]
    ds.imgs = ds.samples
    ds.targets = [label for _, label in ds.samples]
    ds.classes = CLASSES.copy()
    ds.class_to_idx = {"non_mammogram": 0, "mammogram": 1}
    return ds


def predict_probs(model, loader, device, use_amp):
    all_y, all_prob = [], []
    model.eval()
    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=(use_amp and device.type == "cuda"),
            ):
                logits = model(images)
            probs = torch.softmax(logits.float(), dim=1)[:, 1]
            all_prob.extend(probs.cpu().tolist())
            all_y.extend(labels.tolist())
    return all_y, all_prob


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="datasets/breast_image_validator")
    parser.add_argument("--output", default="saved_models/breast_image_validator.pth")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--no-pretrained", action="store_true")
    args = parser.parse_args()

    root = Path(args.data)
    if not root.exists():
        raise FileNotFoundError(f"Dataset directory not found: {root.resolve()}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    datasets_by_split = {
        split: make_dataset(root, split, args.image_size, split == "train")
        for split in ("train", "val", "test")
    }

    for split, ds in datasets_by_split.items():
        counts = {
            name: sum(1 for target in ds.targets if target == idx)
            for idx, name in enumerate(CLASSES)
        }
        print(f"{split}: {len(ds)} images | {counts}")
        if len(ds) == 0 or any(v == 0 for v in counts.values()):
            raise ValueError(f"{split} split is empty or missing a class: {counts}")

    loaders = {
        split: DataLoader(
            ds,
            batch_size=args.batch_size,
            shuffle=(split == "train"),
            num_workers=args.workers,
            pin_memory=(device.type == "cuda"),
        )
        for split, ds in datasets_by_split.items()
    }

    train_counts = torch.bincount(
        torch.tensor(datasets_by_split["train"].targets), minlength=2
    ).float()
    class_weights = train_counts.sum() / (2.0 * train_counts)
    class_weights = class_weights.to(device)
    print("Class weights [non_mammogram, mammogram]:", class_weights.tolist())

    model = build_model(pretrained=not args.no_pretrained).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_val_balanced = -1.0
    best_state = None

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        total_correct = 0
        total_seen = 0

        for images, labels in loaders["train"]:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=(device.type == "cuda"),
            ):
                logits = model(images)
                loss = criterion(logits, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            batch_n = labels.size(0)
            total_loss += loss.item() * batch_n
            total_correct += (logits.argmax(1) == labels).sum().item()
            total_seen += batch_n

        val_y, val_prob = predict_probs(
            model, loaders["val"], device, use_amp=True
        )
        val_pred = [int(p >= 0.5) for p in val_prob]
        val_balanced = balanced_accuracy_score(val_y, val_pred)

        print(
            f"Epoch {epoch + 1:02d}/{args.epochs} | "
            f"train_loss={total_loss / max(total_seen, 1):.4f} | "
            f"train_acc={total_correct / max(total_seen, 1):.4f} | "
            f"val_bal_acc@0.50={val_balanced:.4f}"
        )

        if val_balanced > best_val_balanced:
            best_val_balanced = val_balanced
            best_state = copy.deepcopy(model.state_dict())

    if best_state is None:
        raise RuntimeError("Training did not produce a valid checkpoint.")

    model.load_state_dict(best_state)

    # Select the operating threshold using validation data only.
    val_y, val_prob = predict_probs(model, loaders["val"], device, use_amp=True)
    candidate_thresholds = [x / 100 for x in range(50, 100)]
    threshold_scores = [
        balanced_accuracy_score(val_y, [int(p >= t) for p in val_prob])
        for t in candidate_thresholds
    ]
    best_threshold = candidate_thresholds[max(range(len(threshold_scores)), key=threshold_scores.__getitem__)]

    # Final test metrics are evaluated once using the validation-selected threshold.
    test_y, test_prob = predict_probs(model, loaders["test"], device, use_amp=True)
    test_pred = [int(p >= best_threshold) for p in test_prob]

    print("\nSelected validation threshold:", best_threshold)
    print("Test accuracy:", round(accuracy_score(test_y, test_pred), 4))
    print("Test balanced accuracy:", round(balanced_accuracy_score(test_y, test_pred), 4))
    print("\nClassification report:")
    print(classification_report(
        test_y, test_pred, labels=[0, 1], target_names=CLASSES,
        digits=4, zero_division=0
    ))
    cm = confusion_matrix(test_y, test_pred, labels=[0, 1])
    print("Confusion matrix [rows=true, cols=predicted]:\n", cm)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state_dict": model.state_dict(),
        "class_names": CLASSES,
        "image_size": args.image_size,
        "mean": MEAN,
        "std": STD,
        "accept_threshold": best_threshold,
        "validation_balanced_accuracy": best_val_balanced,
        "test_accuracy": accuracy_score(test_y, test_pred),
        "test_balanced_accuracy": balanced_accuracy_score(test_y, test_pred),
        "confusion_matrix": cm.tolist(),
    }, output_path)

    metrics_path = output_path.with_name("breast_validator_test_metrics.json")
    metrics = {
        "class_names": CLASSES,
        "accept_threshold": best_threshold,
        "validation_balanced_accuracy_at_0_50": best_val_balanced,
        "test_accuracy": accuracy_score(test_y, test_pred),
        "test_balanced_accuracy": balanced_accuracy_score(test_y, test_pred),
        "confusion_matrix_rows_true_cols_pred": cm.tolist(),
        "classification_report": classification_report(
            test_y, test_pred, labels=[0, 1], target_names=CLASSES,
            output_dict=True, zero_division=0
        ),
    }
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print("\nSaved checkpoint:", output_path.resolve())
    print("Saved metrics:", metrics_path.resolve())
    print("\nReminder: this is an image-type screening model, not a diagnostic model.")
    print("Review false accepts/rejects and test on independent external images.")


if __name__ == "__main__":
    main()
