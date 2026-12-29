from pathlib import Path
import json
from breast_analysis_common import *

def main():
    args = get_args("Visualize convolutional and hidden-layer outputs for breast models")
    device = get_device()
    models = get_selected_models(load_models(args.model_dir, device), args.model)
    for name, model in models.items():
        model.eval()
        sample_path, label, x = make_sample(args.data, image_transform(name), device)
        captured = run_hooks(model, x, name, device)
        out_dir = Path(args.out) / name / "hidden_layers"
        out_dir.mkdir(parents=True, exist_ok=True)
        manifest = {}
        for layer, tensor in captured.items():
            manifest[layer] = list(tensor.shape)
            save_path = out_dir / f"{layer}.png"
            save_tensor_plot(tensor, save_path, f"{name}: {layer}")
            print(f"{name}: {layer} shape={tuple(tensor.shape)} -> {save_path}")
        (out_dir / "layer_shapes.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(f"Sample: {sample_path} | label: {CLASS_NAMES[label]}")
    print("\nHidden-layer analysis complete.")

if __name__ == "__main__":
    main()
