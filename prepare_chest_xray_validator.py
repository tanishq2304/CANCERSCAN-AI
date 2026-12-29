from pathlib import Path
import random
import shutil

# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent

POSITIVE_ROOT = Path(r"C:\Users\tanis\Downloads\chest_xray\chest_xray")
NEGATIVE_ROOT = PROJECT_ROOT / "datasets" / "non_cxr_source" / "imagenette2-160"
OUTPUT_ROOT = PROJECT_ROOT / "datasets" / "chest_xray_validator"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SEED = 42
random.seed(SEED)


def collect_images(folder):
    if not folder.exists():
        raise FileNotFoundError(f"Folder not found: {folder}")

    files = [
        p for p in folder.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    ]
    return sorted(files)


def copy_images(files, destination, prefix):
    destination.mkdir(parents=True, exist_ok=True)

    for index, source in enumerate(files):
        # Prefix + index prevents filename collisions between source classes.
        target = destination / f"{prefix}_{index:06d}{source.suffix.lower()}"
        shutil.copy2(source, target)


def choose_and_copy_negative(source_files, count, destination, prefix):
    if len(source_files) < count:
        raise ValueError(
            f"Not enough negative images for {prefix}: "
            f"need {count}, found {len(source_files)}."
        )

    selected = random.sample(source_files, count)
    copy_images(selected, destination, prefix)


def main():
    # Positive class: both Cancer and NORMAL chest X-rays are valid X-rays.
    positive_by_split = {}
    for split in ("train", "val", "test"):
        split_folder = POSITIVE_ROOT / split
        if not split_folder.exists():
            raise FileNotFoundError(
                f"Expected split folder is missing: {split_folder}"
            )

        images = collect_images(split_folder)
        if not images:
            raise RuntimeError(f"No images found in {split_folder}")

        positive_by_split[split] = images

    # Imagenette has train and val source splits.
    negative_train = collect_images(NEGATIVE_ROOT / "train")
    negative_val_pool = collect_images(NEGATIVE_ROOT / "val")

    if not negative_train or not negative_val_pool:
        raise RuntimeError(
            "Imagenette folders were not found. Expected "
            "datasets/non_cxr_source/imagenette2-160/train and /val. "
            "Check the downloaded folder name."
        )

    # Split Imagenette's official validation pool into separate validator
    # validation and test samples. The same negative image is never reused.
    random.shuffle(negative_val_pool)

    counts = {
        split: len(images)
        for split, images in positive_by_split.items()
    }

    needed_val_test = counts["val"] + counts["test"]
    if len(negative_val_pool) < needed_val_test:
        raise ValueError(
            f"Imagenette validation pool has {len(negative_val_pool)} images, "
            f"but {needed_val_test} are needed to balance validator val+test."
        )

    negative_val = negative_val_pool[:counts["val"]]
    negative_test = negative_val_pool[
        counts["val"]:counts["val"] + counts["test"]
    ]

    negative_train_count = counts["train"]
    if len(negative_train) < negative_train_count:
        raise ValueError(
            f"Imagenette train has {len(negative_train)} images, "
            f"but {negative_train_count} are needed to balance validator train."
        )

    negative_train_selected = random.sample(
        negative_train, negative_train_count
    )

    # Remove an old generated dataset to avoid stale/duplicate files.
    if OUTPUT_ROOT.exists():
        shutil.rmtree(OUTPUT_ROOT)

    # Copy positive and negative samples into ImageFolder-compatible folders.
    negative_sets = {
        "train": negative_train_selected,
        "val": negative_val,
        "test": negative_test,
    }

    for split in ("train", "val", "test"):
        positive_destination = OUTPUT_ROOT / split / "chest_xray"
        negative_destination = OUTPUT_ROOT / split / "non_chest_xray"

        copy_images(
            positive_by_split[split],
            positive_destination,
            f"cxr_{split}"
        )
        copy_images(
            negative_sets[split],
            negative_destination,
            f"noncxr_{split}"
        )

    print("\nDataset preparation complete.")
    print(f"Output: {OUTPUT_ROOT}\n")

    for split in ("train", "val", "test"):
        positive_count = len(list((OUTPUT_ROOT / split / "chest_xray").glob("*")))
        negative_count = len(list((OUTPUT_ROOT / split / "non_chest_xray").glob("*")))
        print(
            f"{split.upper():5s} | "
            f"Chest X-ray: {positive_count:5d} | "
            f"Non-Chest X-ray: {negative_count:5d}"
        )

    print(
        "\nLabels: chest_xray = 1 (valid chest radiograph), "
        "non_chest_xray = 0 (Imagenette natural image)."
    )
    print(
        "Note: This is a first-pass validator dataset. Test it later on "
        "screenshots, documents, other medical images, and varied real-world "
        "photos before relying on rejection decisions."
    )


if __name__ == "__main__":
    main()
