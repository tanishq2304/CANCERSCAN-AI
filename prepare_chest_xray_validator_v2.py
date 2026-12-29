from pathlib import Path
import random
import shutil

PROJECT_ROOT = Path(__file__).resolve().parent
POSITIVE_ROOT = Path(r"C:\Users\tanis\Downloads\chest_xray\chest_xray")
NEGATIVE_ROOT = PROJECT_ROOT / "datasets" / "non_cxr_source" / "imagenette2-160"
OUTPUT_ROOT = PROJECT_ROOT / "datasets" / "chest_xray_validator"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SEED = 42
VAL_FRACTION = 0.10
random.seed(SEED)


def collect_images(folder):
    if not folder.exists():
        raise FileNotFoundError(f"Folder not found: {folder}")
    return sorted(
        p for p in folder.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def copy_images(files, destination, prefix):
    destination.mkdir(parents=True, exist_ok=True)
    for index, source in enumerate(files):
        target = destination / f"{prefix}_{index:06d}{source.suffix.lower()}"
        shutil.copy2(source, target)


def main():
    # Use original training images to create a meaningful validation split.
    # The source's val folder has only 16 images, so it is not used.
    positive_train_pool = []
    for class_folder in ("Cancer", "NORMAL"):
        positive_train_pool.extend(
            collect_images(POSITIVE_ROOT / "train" / class_folder)
        )

    positive_test = []
    for class_folder in ("Cancer", "NORMAL"):
        positive_test.extend(
            collect_images(POSITIVE_ROOT / "test" / class_folder)
        )

    if not positive_train_pool or not positive_test:
        raise RuntimeError("Could not find positive train/test X-ray images.")

    random.shuffle(positive_train_pool)
    val_count = max(1, round(len(positive_train_pool) * VAL_FRACTION))
    positive_val = positive_train_pool[:val_count]
    positive_train = positive_train_pool[val_count:]

    negative_train_pool = collect_images(NEGATIVE_ROOT / "train")
    negative_test_pool = collect_images(NEGATIVE_ROOT / "val")

    if len(negative_train_pool) < len(positive_train) + len(positive_val):
        raise RuntimeError(
            "Not enough Imagenette train images for balanced train and val."
        )
    if len(negative_test_pool) < len(positive_test):
        raise RuntimeError(
            "Not enough Imagenette validation images to balance the test set."
        )

    random.shuffle(negative_train_pool)
    negative_train = negative_train_pool[:len(positive_train)]
    negative_val = negative_train_pool[
        len(positive_train):len(positive_train) + len(positive_val)
    ]

    random.shuffle(negative_test_pool)
    negative_test = negative_test_pool[:len(positive_test)]

    if OUTPUT_ROOT.exists():
        shutil.rmtree(OUTPUT_ROOT)

    splits = {
        "train": (positive_train, negative_train),
        "val": (positive_val, negative_val),
        "test": (positive_test, negative_test),
    }

    for split, (positive_files, negative_files) in splits.items():
        copy_images(
            positive_files,
            OUTPUT_ROOT / split / "chest_xray",
            f"cxr_{split}",
        )
        copy_images(
            negative_files,
            OUTPUT_ROOT / split / "non_chest_xray",
            f"noncxr_{split}",
        )

    print("\nBalanced validator dataset prepared.")
    print(f"Output: {OUTPUT_ROOT}\n")
    for split, (positive_files, negative_files) in splits.items():
        print(
            f"{split.upper():5s} | "
            f"Chest X-ray: {len(positive_files):5d} | "
            f"Non-Chest X-ray: {len(negative_files):5d}"
        )

    print(
        "\nNote: Original source validation split was not used because it "
        "contains only 16 images. Validation images are held out from the "
        "original training folder. The original test folder is kept separate."
    )
    print(
        "This is a first-pass validator: Imagenette contains natural images, "
        "not all possible invalid inputs. Evaluate separately on screenshots, "
        "documents, other medical images, and varied photographs."
    )


if __name__ == "__main__":
    main()
