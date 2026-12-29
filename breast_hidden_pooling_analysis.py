"""
Breast Cancer hidden-layer and pooling visualizer.

Requires breast_model_adapter.py implementing:
  load_breast_models(checkpoints, device) -> dict of three eval-mode torch models
  get_visualization_input() -> preprocessed [C,H,W] tensor matching training.

Custom IVAF/multiview architectures cannot safely be reconstructed from checkpoint
files alone. Use the exact classes and preprocessing from your training project.
"""
from pathlib import Path
import csv
import numpy as np
import torch
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs" / "breast_cancer_analysis" / "hidden_pooling"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CHECKPOINTS = {
    "resnet50_ivaf": ROOT / "saved_models" / "breast_resnet50_ivaf_stage3_improved_best.pth",
    "densenet121_multiview": ROOT / "saved_models" / "breast_densenet121_multiview_512_best.pth",
    "roi_lesion_classifier": ROOT / "saved_models" / "breast_roi_lesion_classifier_best.pth",
}

try:
    from breast_model_adapter import load_breast_models, get_visualization_input
except ImportError as exc:
    raise SystemExit(
        "Missing breast_model_adapter.py. Create it from the adapter template "
        "and connect the actual training model classes and preprocessing."
    ) from exc


def selected_layers(model):
    convs, pools = [], []
    for name, module in model.named_modules():
        if not name:
            continue
        if isinstance(module, torch.nn.Conv2d):
            convs.append((name, module))
        elif isinstance(module, (torch.nn.AvgPool2d, torch.nn.AdaptiveAvgPool2d,
                                 torch.nn.MaxPool2d)):
            pools.append((name, module))
    return convs[-4:] + pools


def capture(model, image):
    activations, handles = {}, []
    layers = selected_layers(model)
    if not layers:
        raise RuntimeError("No convolutional or pooling layers found.")

    def make_hook(name):
        def hook(module, inputs, output):
            if torch.is_tensor(output):
                activations[name] = output.detach().float().cpu()
        return hook

    for name, module in layers:
        handles.append(module.register_forward_hook(make_hook(name)))
    try:
        model.eval()
        with torch.inference_mode():
            model(image.unsqueeze(0).to(DEVICE))
    finally:
        for handle in handles:
            handle.remove()
    return activations


def save_feature_maps(tensor, path, title):
    if tensor.ndim == 4:
        tensor = tensor[0]
    if tensor.ndim != 3:
        return
    count = min(16, tensor.shape[0])
    rows = int(np.ceil(count / 4))
    fig, axes = plt.subplots(rows, 4, figsize=(12, rows * 3), squeeze=False)
    for i, ax in enumerate(axes.flat):
        ax.axis("off")
        if i < count:
            ax.imshow(tensor[i].numpy(), cmap="viridis")
            ax.set_title(f"Channel {i}", fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_pooling(tensor, csv_path, png_path, title):
    if tensor.ndim == 4:
        vector = tensor[0].flatten().numpy()
    elif tensor.ndim == 2:
        vector = tensor[0].flatten().numpy()
    else:
        vector = tensor.flatten().numpy()

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["feature_index", "value"])
        writer.writerows(enumerate(vector.tolist()))

    fig, axes = plt.subplots(2, 1, figsize=(14, 6))
    axes[0].plot(np.arange(len(vector)), vector, linewidth=0.8)
    axes[0].set_title(title + " – pooled feature values")
    axes[0].set_xlabel("Feature index")
    axes[0].set_ylabel("Activation")
    axes[1].imshow(vector.reshape(1, -1), aspect="auto", cmap="viridis")
    axes[1].set_title("Pooling output heatmap")
    axes[1].set_yticks([])
    axes[1].set_xlabel("Feature index")
    fig.tight_layout()
    fig.savefig(png_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return vector.shape


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for path in CHECKPOINTS.values():
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {path}")

    models = load_breast_models(checkpoints=CHECKPOINTS, device=DEVICE)
    required = set(CHECKPOINTS)
    if not isinstance(models, dict) or not required.issubset(models):
        raise ValueError(f"Adapter must return model keys: {sorted(required)}")

    image = get_visualization_input()
    if not torch.is_tensor(image) or image.ndim != 3:
        raise ValueError("get_visualization_input() must return a [C,H,W] tensor.")

    dimension_lines = []
    for model_name in CHECKPOINTS:
        model = models[model_name].to(DEVICE).eval()
        activations = capture(model, image)
        model_dir = OUT / model_name
        model_dir.mkdir(parents=True, exist_ok=True)

        for layer_name, tensor in activations.items():
            safe = layer_name.replace(".", "_")
            dimension_lines.append(f"{model_name}.{layer_name}: {tuple(tensor.shape)}")
            if tensor.ndim in (3, 4):
                save_feature_maps(
                    tensor, model_dir / f"{safe}_feature_maps.png",
                    f"{model_name} – {layer_name}"
                )
            if any(x in layer_name.lower() for x in ("pool", "global")):
                shape = save_pooling(
                    tensor,
                    model_dir / f"{safe}_pooling_values.csv",
                    model_dir / f"{safe}_pooling.png",
                    f"{model_name} – {layer_name}"
                )
                dimension_lines.append(f"  flattened pooling vector: {shape}")

    (OUT / "layer_dimensions.txt").write_text(
        "Breast model captured layer dimensions\n=======================================\n"
        + "\n".join(dimension_lines) + "\n",
        encoding="utf-8"
    )
    print("\nHidden-layer and pooling images saved to:")
    print(OUT)


if __name__ == "__main__":
    main()
