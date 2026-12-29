"""
Prepare the Breast Image Validator ImageFolder dataset.

Run from the CancerScan project root:
    python prepare_breast_validator_dataset.py

Sources:
  Mammograms:
    C:\\Users\\tanis\\OneDrive\\Desktop\\breast cancer\\CANCERSCAN-AI\\datasets
  Existing non-mammograms:
    datasets/chest_xray_validator_clean/{train,val,test}/{chest_xray,non_chest_xray}
  Supplementary web negatives:
    datasets/breast_validator_web_negatives/images

Output:
  datasets/breast_image_validator/{train,val,test}/{mammogram,non_mammogram}

The script copies images; it does not move or alter source files.
Mammograms are split by their immediate parent folder as a best-effort
grouping proxy. Without CBIS-DDSM patient metadata, this is NOT proof of
patient-level separation.
"""

import csv
import random
import shutil
from collections import defaultdict
from pathlib import Path

from PIL import Image, UnidentifiedImageError

PROJECT = Path.cwd()
MAMMOGRAM_ROOT = Path(
    r"C:\Users\tanis\OneDrive\Desktop\breast cancer\CANCERSCAN-AI\datasets"
)
NEGATIVE_ROOT = PROJECT / "datasets" / "chest_xray_validator_clean"
WEB_NEGATIVE_ROOT = PROJECT / "datasets" / "breast_validator_web_negatives" / "images"
OUTPUT_ROOT = PROJECT / "datasets" / "breast_image_validator"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
SEED = 42
SPLIT_RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}


def valid_image(path: Path) -> bool:
    try:
        with Image.open(path) as im:
            im.verify()
        return True
    except (UnidentifiedImageError, OSError, ValueError):
        return False


def split_groups(group_names):
    names = list(group_names)
    random.Random(SEED).shuffle(names)
    n = len(names)
    n_train = int(n * SPLIT_RATIOS["train"])
    n_val = int(n * SPLIT_RATIOS["val"])
    return {
        "train": set(names[:n_train]),
        "val": set(names[n_train:n_train + n_val]),
        "test": set(names[n_train + n_val:]),
    }


def copy_one(src: Path, split: str, class_name: str, index: int, manifest_rows):
    destination_dir = OUTPUT_ROOT / split / class_name
    destination_dir.mkdir(parents=True, exist_ok=True)
    # Unique sequential names avoid collisions between different source folders.
    destination = destination_dir / f"{class_name}_{index:06d}{src.suffix.lower()}"
    shutil.copy2(src, destination)
    manifest_rows.append({
        "split": split,
        "class": class_name,
        "copied_file": str(destination.relative_to(PROJECT)),
        "source_file": str(src),
    })


def main():
    for required in (MAMMOGRAM_ROOT, NEGATIVE_ROOT, WEB_NEGATIVE_ROOT):
        if not required.exists():
            raise FileNotFoundError(f"Required source folder not found: {required}")

    # Gather mammograms and group by immediate parent directory.
    mammograms = [
        p for p in MAMMOGRAM_ROOT.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    ]
    mammograms = [p for p in mammograms if valid_image(p)]
    if not mammograms:
        raise RuntimeError(f"No readable mammogram images found in {MAMMOGRAM_ROOT}")

    groups = defaultdict(list)
    for image_path in mammograms:
        groups[str(image_path.parent)].append(image_path)

    group_splits = split_groups(groups.keys())
    print(f"Mammograms found: {len(mammograms)}")
    print(f"Mammogram parent-folder groups: {len(groups)}")
    for split in ("train", "val", "test"):
        print(f"  {split} mammogram groups: {len(group_splits[split])}")

    # Create fresh output folders so stale copies cannot contaminate the split.
    if OUTPUT_ROOT.exists():
        shutil.rmtree(OUTPUT_ROOT)
    for split in ("train", "val", "test"):
        for class_name in ("mammogram", "non_mammogram"):
            (OUTPUT_ROOT / split / class_name).mkdir(parents=True, exist_ok=True)

    manifest_rows = []
    mammogram_index = 0

    for split in ("train", "val", "test"):
        for group in sorted(group_splits[split]):
            for src in groups[group]:
                mammogram_index += 1
                copy_one(src, split, "mammogram", mammogram_index, manifest_rows)

    # Preserve the existing validator's train/val/test allocation.
    negative_index = defaultdict(int)
    for split in ("train", "val", "test"):
        for source_class in ("chest_xray", "non_chest_xray"):
            source_dir = NEGATIVE_ROOT / split / source_class
            if not source_dir.exists():
                raise FileNotFoundError(f"Expected negative class folder missing: {source_dir}")
            files = sorted(
                p for p in source_dir.rglob("*")
                if p.is_file() and p.suffix.lower() in IMAGE_EXTS and valid_image(p)
            )
            for src in files:
                negative_index[split] += 1
                copy_one(src, split, "non_mammogram", negative_index[split], manifest_rows)

    # Split the downloaded web images independently and add them to the matching splits.
    web_files = sorted(
        p for p in WEB_NEGATIVE_ROOT.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS and valid_image(p)
    )
    random.Random(SEED).shuffle(web_files)
    n_train = int(len(web_files) * 0.70)
    n_val = int(len(web_files) * 0.15)
    web_split_files = {
        "train": web_files[:n_train],
        "val": web_files[n_train:n_train + n_val],
        "test": web_files[n_train + n_val:],
    }

    for split, files in web_split_files.items():
        for src in files:
            negative_index[split] += 1
            copy_one(src, split, "non_mammogram", negative_index[split], manifest_rows)

    manifest_path = OUTPUT_ROOT / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f, fieldnames=["split", "class", "copied_file", "source_file"]
        )
        writer.writeheader()
        writer.writerows(manifest_rows)

    print("\nDataset prepared:")
    for split in ("train", "val", "test"):
        for class_name in ("mammogram", "non_mammogram"):
            count = len(list((OUTPUT_ROOT / split / class_name).glob("*")))
            print(f"{split:5s} {class_name:14s}: {count}")
    print(f"\nOutput: {OUTPUT_ROOT.resolve()}")
    print(f"Manifest: {manifest_path.resolve()}")
    print("\nReminder: parent-folder grouping is only a proxy. Confirm patient-level")
    print("separation from official CBIS-DDSM metadata before reporting clinical")
    print("or research test metrics as patient-independent.")


if __name__ == "__main__":
    main()
