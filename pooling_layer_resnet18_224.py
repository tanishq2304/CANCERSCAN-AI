import csv
import numpy as np
import torch

from lung_resnet18_common import (
    load_model_and_dataset, OUTPUT_DIR, get_checkpoint_metadata
)


def main():
    model, dataset, loader, device, classes = load_model_and_dataset()

    # Capture the output of ResNet18's Adaptive Average Pooling layer.
    captured = []

    def pooling_hook(module, inputs, output):
        captured.append(output.detach().cpu())

    hook_handle = model.avgpool.register_forward_hook(pooling_hook)

    all_features = []
    rows = []
    sample_index = 0

    try:
        with torch.inference_mode():
            for images, labels in loader:
                images = images.to(device, non_blocking=True)
                _ = model(images)

                if not captured:
                    raise RuntimeError("The avgpool hook did not capture any output.")

                pooled = captured.pop(0)  # [batch, 512, 1, 1]
                flattened = torch.flatten(pooled, start_dim=1)  # [batch, 512]
                feature_array = flattened.numpy()
                all_features.append(feature_array)

                for offset, feature_vector in enumerate(feature_array):
                    dataset_index = sample_index + offset
                    image_path, actual_label = dataset.samples[dataset_index]
                    row = {
                        "image_path": image_path,
                        "actual_class": classes[actual_label],
                    }
                    row.update({
                        f"feature_{i:03d}": float(value)
                        for i, value in enumerate(feature_vector)
                    })
                    rows.append(row)

                sample_index += len(labels)
    finally:
        hook_handle.remove()

    features = np.concatenate(all_features, axis=0)
    np.save(OUTPUT_DIR / "pooling_features.npy", features)

    csv_path = OUTPUT_DIR / "pooling_features.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        fieldnames = ["image_path", "actual_class"] + [
            f"feature_{i:03d}" for i in range(features.shape[1])
        ]
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    info = (
        "RESNET18 ADAPTIVE AVERAGE POOLING LAYER\n"
        "=======================================\n"
        f"Checkpoint: {get_checkpoint_metadata()['checkpoint']}\n"
        "Layer: model.avgpool\n"
        f"Layer architecture: {model.avgpool}\n"
        "Input to pooling layer: [batch, 512, 7, 7] (typical for 224x224 ResNet18 input)\n"
        "Output from pooling layer: [batch, 512, 1, 1]\n"
        "Flattened feature vector: [batch, 512]\n"
        f"Extracted feature matrix: {features.shape}\n"
        f"Test images processed: {len(dataset)}\n"
        f"Device: {device}\n"
        "Files: pooling_features.npy and pooling_features.csv\n"
    )
    (OUTPUT_DIR / "pooling_layer_output.txt").write_text(info, encoding="utf-8")

    print(info)
    print(f"Pooling features saved to:\n{OUTPUT_DIR}")


if __name__ == "__main__":
    main()
