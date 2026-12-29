"""
Breast cancer ensemble evaluation.

Requires breast_model_adapter.py implementing:
  load_breast_ensemble(checkpoints, device)
  get_breast_test_loader()

The adapter must use the project's actual breast ensemble inference pipeline and
the true breast cancer classification TEST split. Do NOT use validator test sets.
Adapter contract:
  ensemble.predict_proba(inputs, device=DEVICE) -> probabilities [batch,2]
  test batches: {"inputs": model_inputs, "labels": tensor}
  labels: 0=Benign, 1=Malignant.
"""
from pathlib import Path
import json
import csv
import numpy as np
import torch
import matplotlib.pyplot as plt
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score, roc_auc_score
)

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs" / "breast_cancer_analysis" / "evaluation"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CLASS_NAMES = ["Benign", "Malignant"]

CHECKPOINTS = {
    "resnet50_ivaf": ROOT / "saved_models" / "breast_resnet50_ivaf_stage3_improved_best.pth",
    "densenet121_multiview": ROOT / "saved_models" / "breast_densenet121_multiview_512_best.pth",
    "roi_lesion_classifier": ROOT / "saved_models" / "breast_roi_lesion_classifier_best.pth",
}

try:
    from breast_model_adapter import load_breast_ensemble, get_breast_test_loader
except ImportError as exc:
    raise SystemExit(
        "Missing breast_model_adapter.py. Connect the real breast model classes, "
        "ensemble inference, transforms, and breast classification test dataset."
    ) from exc


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for path in CHECKPOINTS.values():
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {path}")

    ensemble = load_breast_ensemble(checkpoints=CHECKPOINTS, device=DEVICE)
    loader = get_breast_test_loader()
    actual, predicted, malignant_scores = [], [], []

    with torch.inference_mode():
        for batch in loader:
            probabilities = ensemble.predict_proba(batch["inputs"], device=DEVICE)
            probabilities = torch.as_tensor(probabilities).detach().cpu()
            labels = torch.as_tensor(batch["labels"]).detach().cpu().long()

            if probabilities.ndim != 2 or probabilities.shape[1] != 2:
                raise ValueError("predict_proba must return [batch,2] probabilities.")
            if len(labels) != len(probabilities):
                raise ValueError("Prediction and label batch sizes do not match.")

            actual.extend(labels.numpy().tolist())
            predicted.extend(probabilities.argmax(dim=1).numpy().tolist())
            malignant_scores.extend(probabilities[:, 1].numpy().tolist())

    if not actual:
        raise RuntimeError("Test loader returned no images.")

    actual = np.asarray(actual)
    predicted = np.asarray(predicted)
    malignant_scores = np.asarray(malignant_scores)

    report_text = classification_report(
        actual, predicted, labels=[0, 1], target_names=CLASS_NAMES,
        digits=4, zero_division=0
    )
    report_dict = classification_report(
        actual, predicted, labels=[0, 1], target_names=CLASS_NAMES,
        output_dict=True, zero_division=0
    )
    cm = confusion_matrix(actual, predicted, labels=[0, 1])
    accuracy = accuracy_score(actual, predicted)

    # Positive class is Malignant (index 1).
    tn, fp, fn, tp = [int(x) for x in cm.ravel()]
    sensitivity = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    try:
        auc = roc_auc_score(actual, malignant_scores)
    except ValueError:
        auc = None

    print("\n" + "=" * 68)
    print("BREAST CANCER ENSEMBLE CLASSIFICATION REPORT")
    print("=" * 68)
    print("Device:", DEVICE)
    print("Test images:", len(actual))
    print(f"Accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")
    print(f"Malignant sensitivity: {sensitivity:.4f}")
    print(f"Malignant specificity: {specificity:.4f}")
    print("ROC-AUC:", f"{auc:.4f}" if auc is not None else "Unavailable")
    print("\nCLASSIFICATION REPORT\n")
    print(report_text)
    print("CONFUSION MATRIX")
    print("Rows=actual [Benign, Malignant]; columns=predicted [Benign, Malignant]")
    print(cm)
    print(f"\nTN={tn}  FP={fp}  FN={fn}  TP={tp}")

    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(cm, cmap="Blues")
    fig.colorbar(image, ax=ax)
    ax.set_xticks([0, 1], CLASS_NAMES)
    ax.set_yticks([0, 1], CLASS_NAMES)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Actual class")
    ax.set_title("Breast Cancer Ensemble – Confusion Matrix")
    for row in range(2):
        for col in range(2):
            ax.text(col, row, str(cm[row, col]), ha="center", va="center", fontsize=14)
    fig.tight_layout()
    fig.savefig(OUT / "confusion_matrix.png", dpi=220)
    plt.close(fig)

    (OUT / "classification_report.txt").write_text(
        f"Test images: {len(actual)}\nAccuracy: {accuracy:.6f}\n"
        f"Malignant sensitivity: {sensitivity:.6f}\n"
        f"Malignant specificity: {specificity:.6f}\nROC-AUC: {auc}\n\n"
        f"{report_text}\nConfusion matrix:\n{cm}\n",
        encoding="utf-8"
    )
    with (OUT / "classification_report.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["class", "precision", "recall", "f1-score", "support"])
        for name in CLASS_NAMES:
            row = report_dict[name]
            writer.writerow([name, row["precision"], row["recall"], row["f1-score"], row["support"]])

    (OUT / "evaluation_metrics.json").write_text(json.dumps({
        "device": str(DEVICE),
        "test_images": len(actual),
        "class_names": CLASS_NAMES,
        "positive_class": "Malignant",
        "accuracy": float(accuracy),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "roc_auc": float(auc) if auc is not None else None,
        "confusion_matrix": cm.tolist(),
        "classification_report": report_dict
    }, indent=4), encoding="utf-8")

    print("\nSaved evaluation files to:")
    print(OUT)


if __name__ == "__main__":
    main()
