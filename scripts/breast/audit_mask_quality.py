from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image


def main():
    root = Path.cwd()
    base = root / "outputs" / "breast_localization"

    if not base.is_dir():
        raise FileNotFoundError(
            f"Could not find {base}\n"
            "Run this script from the CANCERSCAN-AI-BREAST-SOURCE project root."
        )

    for split in ["train", "val", "test"]:
        csv_path = base / f"{split}_prepared_512.csv"

        if not csv_path.is_file():
            print(f"\n{split.upper()}: CSV not found: {csv_path}")
            continue

        df = pd.read_csv(csv_path)
        percentages = []
        empty_masks = 0
        missing_masks = 0
        unreadable_masks = 0

        for mask_path in df["mask_path"]:
            path = Path(mask_path)

            if not path.is_file():
                missing_masks += 1
                continue

            try:
                mask = np.asarray(Image.open(path).convert("L"))
            except Exception as exc:
                unreadable_masks += 1
                print(f"Could not read mask: {path} ({exc})")
                continue

            binary = mask > 127
            percentages.append(float(binary.mean() * 100))

            if not binary.any():
                empty_masks += 1

        print(f"\n{'=' * 45}")
        print(split.upper())
        print(f"{'=' * 45}")
        print("CSV records:", len(df))
        print("Missing masks:", missing_masks)
        print("Unreadable masks:", unreadable_masks)
        print("Empty masks:", empty_masks)

        if percentages:
            print("Valid masks analysed:", len(percentages))
            print("Mean tumour area (%):", round(float(np.mean(percentages)), 4))
            print("Median tumour area (%):", round(float(np.median(percentages)), 4))
            print("Minimum tumour area (%):", round(float(np.min(percentages)), 4))
            print("Maximum tumour area (%):", round(float(np.max(percentages)), 4))
        else:
            print("No readable masks available for area analysis.")

    print("\nMask quality audit complete.")
    print("No dataset files or CSV manifests were modified.")

if __name__ == "__main__":
    main()
