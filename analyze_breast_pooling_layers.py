from pathlib import Path
import json
from breast_analysis_common import *

def main():
    args = get_args("Visualize pooling-layer outputs for breast cancer models")
    device = get_device()
    models = get_selected_models(load_models(args.model_dir, device), args.model)
    for name, model in models.items():
        model.eval()
        sample_path, label, x = make_sample(args.data, image_transform(name), device)
        captured = run_hooks(model, x, name, device)
        out_dir = Path(args.out) / name / "pooling"
        out_dir.mkdir(parents=True, exist_ok=True)
        matched = 0
        for layer, tensor in captured.items():
            lname = layer.lower()
            if "pool" in lname or "gap" in lname or "gmp" in lname:
                save_path = out_dir / f"{layer}.png"
                save_tensor_plot(tensor, save_path, f"{name}: {layer}")
                matched += 1
                print(f"{name}: {layer} shape={tuple(tensor.shape)} -> {save_path}")
        # Save activation dimensions for reproducibility.
        shapes = {k: list(v.shape) for k,v in captured.items() if any(s in k.lower() for s in ("pool","gap","gmp"))}
        (out_dir / "pooling_shapes.json").write_text(json.dumps(shapes, indent=2), encoding="utf-8")
        if not matched:
            print(f"WARNING: No pooling-named modules found for {name}. Inspect model module names.")
        print(f"Sample: {sample_path} | label: {CLASS_NAMES[label]}")
    print("\nPooling analysis complete.")

if __name__ == "__main__":
    main()
