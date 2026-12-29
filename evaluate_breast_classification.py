from pathlib import Path
import json
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_recall_fscore_support
from breast_analysis_common import *

def main():
    args = get_args("Generate BENIGN/MALIGNANT classification reports for breast models")
    device = get_device()
    models = get_selected_models(load_models(args.model_dir, device), args.model)
    items = find_images(args.data)
    out_root = Path(args.out) / "evaluation"
    out_root.mkdir(parents=True, exist_ok=True)
    summary = {}
    for name, model in models.items():
        model.eval()
        y_true, y_pred = [], []
        for path, label in items:
            pred, _ = predict_one(name, model, path, device)
            y_true.append(label); y_pred.append(pred)
        report = classification_report(y_true, y_pred, labels=[0,1],
                                       target_names=CLASS_NAMES, digits=4, zero_division=0)
        cm = confusion_matrix(y_true, y_pred, labels=[0,1])
        acc = accuracy_score(y_true, y_pred)
        p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
        summary[name] = {"accuracy": float(acc), "malignant_precision": float(p),
                         "malignant_recall": float(r), "malignant_f1": float(f1),
                         "confusion_matrix": cm.tolist(), "classification_report": report}
        print(f"\n========== {name.upper()} ==========")
        print(f"Accuracy: {acc:.4f} ({acc*100:.2f}%)")
        print(f"Malignant Precision: {p:.4f} | Recall: {r:.4f} | F1: {f1:.4f}")
        print("\nClassification Report:\n" + report)
        print("Confusion Matrix (rows=actual, columns=predicted; BENIGN, MALIGNANT):")
        print(cm)
        (out_root / f"{name}_classification_report.txt").write_text(report, encoding="utf-8")
    (out_root / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved reports and metrics to: {out_root.resolve()}")

if __name__ == "__main__":
    main()
