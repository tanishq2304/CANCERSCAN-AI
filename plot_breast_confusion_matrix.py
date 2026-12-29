from pathlib import Path
import numpy as np
from sklearn.metrics import confusion_matrix
from breast_analysis_common import *

def main():
    args = get_args("Generate confusion matrix plots for breast models")
    device = get_device()
    models = get_selected_models(load_models(args.model_dir, device), args.model)
    items = find_images(args.data)
    out_dir = Path(args.out) / "evaluation" / "confusion_matrices"
    out_dir.mkdir(parents=True, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for name, model in models.items():
        model.eval()
        y_true, y_pred = [], []
        for path, label in items:
            pred, _ = predict_one(name, model, path, device)
            y_true.append(label); y_pred.append(pred)
        cm = confusion_matrix(y_true, y_pred, labels=[0,1])
        fig, ax = plt.subplots(figsize=(6,5))
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks([0,1], CLASS_NAMES); ax.set_yticks([0,1], CLASS_NAMES)
        ax.set_xlabel("Predicted label"); ax.set_ylabel("Actual label")
        ax.set_title(f"{name.replace('_',' ').title()} - Confusion Matrix")
        for (i,j), value in np.ndenumerate(cm):
            ax.text(j, i, str(value), ha="center", va="center")
        fig.colorbar(im, ax=ax)
        fig.tight_layout()
        path = out_dir / f"{name}_confusion_matrix.png"
        fig.savefig(path, dpi=180); plt.close(fig)
        print(f"\n{name.upper()} confusion matrix:\n{cm}\nSaved: {path.resolve()}")
    print(f"\nAll confusion matrices saved in: {out_dir.resolve()}")

if __name__ == "__main__":
    main()
