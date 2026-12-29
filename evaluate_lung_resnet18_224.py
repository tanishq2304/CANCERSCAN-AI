import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    roc_auc_score, roc_curve
)
import torch

from lung_resnet18_common import (
    load_model_and_dataset, OUTPUT_DIR, get_checkpoint_metadata
)


def main():
    model, dataset, loader, device, classes = load_model_and_dataset()
    y_true, y_pred, cancer_scores, filenames = [], [], [], []

    print(f"Device: {device}")
    print(f"Checkpoint: {get_checkpoint_metadata()['checkpoint']}")
    print(f"Classes: {classes}")
    print(f"Test images: {len(dataset)}")

    with torch.inference_mode():
        sample_index = 0
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            logits = model(images)
            probabilities = torch.softmax(logits, dim=1)
            predictions = torch.argmax(probabilities, dim=1)

            batch_size = labels.size(0)
            batch_paths = [
                dataset.samples[i][0]
                for i in range(sample_index, sample_index + batch_size)
            ]
            filenames.extend(batch_paths)
            y_true.extend(labels.cpu().numpy().tolist())
            y_pred.extend(predictions.cpu().numpy().tolist())
            cancer_scores.extend(probabilities[:, classes.index("Cancer")].cpu().numpy().tolist())
            sample_index += batch_size

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    cancer_scores = np.asarray(cancer_scores)

    report_text = classification_report(
        y_true, y_pred, labels=[0, 1], target_names=classes,
        digits=4, zero_division=0
    )
    report_dict = classification_report(
        y_true, y_pred, labels=[0, 1], target_names=classes,
        output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    accuracy = accuracy_score(y_true, y_pred)

    # Rows are actual classes [Cancer, NORMAL]; columns are predicted classes.
    cancer_tp = int(cm[0, 0])
    cancer_fn = int(cm[0, 1])
    normal_fp = int(cm[1, 0])
    normal_tn = int(cm[1, 1])
    cancer_sensitivity = cancer_tp / (cancer_tp + cancer_fn) if (cancer_tp + cancer_fn) else 0.0
    cancer_specificity = normal_tn / (normal_tn + normal_fp) if (normal_tn + normal_fp) else 0.0

    try:
        roc_auc = roc_auc_score((y_true == classes.index("Cancer")).astype(int), cancer_scores)
        fpr, tpr, _ = roc_curve((y_true == classes.index("Cancer")).astype(int), cancer_scores)
    except ValueError:
        roc_auc, fpr, tpr = None, None, None

    # Save readable classification report.
    summary = (
        "LUNG CANCER - RESNET18 (224x224) TEST EVALUATION\n"
        "================================================\n"
        f"Checkpoint: {get_checkpoint_metadata()['checkpoint']}\n"
        f"Test images: {len(dataset)}\n"
        f"Device: {device}\n"
        f"Accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)\n"
        f"Cancer sensitivity/recall: {cancer_sensitivity:.4f}\n"
        f"Cancer specificity: {cancer_specificity:.4f}\n"
        f"ROC-AUC: {roc_auc:.4f}\n\n"
        "CLASSIFICATION REPORT\n"
        f"{report_text}\n"
        "CONFUSION MATRIX (rows=actual, columns=predicted; Cancer, NORMAL)\n"
        f"{cm}\n"
    )
    (OUTPUT_DIR / "classification_report.txt").write_text(summary, encoding="utf-8")

    pd.DataFrame(report_dict).transpose().to_csv(
        OUTPUT_DIR / "classification_report.csv", index_label="Class"
    )
    pd.DataFrame(
        cm, index=["Actual_Cancer", "Actual_NORMAL"],
        columns=["Predicted_Cancer", "Predicted_NORMAL"]
    ).to_csv(OUTPUT_DIR / "confusion_matrix.csv")

    predictions_df = pd.DataFrame({
        "image_path": filenames,
        "actual_class": [classes[i] for i in y_true],
        "predicted_class": [classes[i] for i in y_pred],
        "cancer_probability": cancer_scores,
        "correct": (y_true == y_pred),
    })
    predictions_df.to_csv(OUTPUT_DIR / "per_image_predictions.csv", index=False)

    # Confusion matrix heatmap.
    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(cm, interpolation="nearest")
    ax.set_title("ResNet18 Lung X-ray - Confusion Matrix")
    fig.colorbar(image, ax=ax)
    ax.set(
        xticks=np.arange(2), yticks=np.arange(2),
        xticklabels=classes, yticklabels=classes,
        xlabel="Predicted label", ylabel="Actual label"
    )
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    threshold = cm.max() / 2 if cm.size else 0
    for row in range(2):
        for col in range(2):
            ax.text(
                col, row, str(cm[row, col]), ha="center", va="center",
                color="white" if cm[row, col] > threshold else "black"
            )
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=200)
    plt.close(fig)

    if fpr is not None:
        fig, ax = plt.subplots(figsize=(7, 6))
        ax.plot(fpr, tpr, label=f"ResNet18 (AUC = {roc_auc:.4f})")
        ax.plot([0, 1], [0, 1], linestyle="--", label="Random classifier")
        ax.set(
            xlabel="False Positive Rate", ylabel="True Positive Rate",
            title="ResNet18 Lung X-ray - ROC Curve",
            xlim=(0, 1), ylim=(0, 1)
        )
        ax.legend(loc="lower right")
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / "roc_curve.png", dpi=200)
        plt.close(fig)

    metrics = {
        **get_checkpoint_metadata(),
        "device": str(device),
        "test_images": len(dataset),
        "accuracy": float(accuracy),
        "cancer_sensitivity_recall": float(cancer_sensitivity),
        "cancer_specificity": float(cancer_specificity),
        "roc_auc": float(roc_auc) if roc_auc is not None else None,
        "confusion_matrix": cm.tolist(),
        "classification_report": report_dict,
    }
    (OUTPUT_DIR / "evaluation_metrics.json").write_text(
        json.dumps(metrics, indent=4), encoding="utf-8"
    )

    print("\n" + summary)
    print(f"\nAll evaluation files saved to:\n{OUTPUT_DIR}")


if __name__ == "__main__":
    main()
