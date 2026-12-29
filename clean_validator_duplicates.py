from pathlib import Path
from collections import defaultdict
from PIL import Image, UnidentifiedImageError
import hashlib
import csv
import shutil
import json

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "datasets" / "chest_xray_validator"
DEST = ROOT / "datasets" / "chest_xray_validator_clean"
REPORT_DIR = ROOT / "outputs" / "chest_xray_validator_clean"
SPLITS = ["train", "val", "test"]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    if not SOURCE.exists():
        raise SystemExit(f"Source dataset not found: {SOURCE}")

    if DEST.exists():
        raise SystemExit(
            f"Destination already exists:\n{DEST}\n"
            "To avoid overwriting anything, rename or move that folder first, then rerun."
        )

    # Build hash -> list of (split, relative path) for every readable image.
    hash_map = defaultdict(list)
    unreadable = []
    for split in SPLITS:
        split_dir = SOURCE / split
        if not split_dir.exists():
            raise SystemExit(f"Missing split folder: {split_dir}")
        for path in split_dir.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in IMAGE_EXTS:
                continue
            try:
                with Image.open(path) as im:
                    im.verify()
                digest = sha256(path)
                rel = path.relative_to(SOURCE)
                hash_map[digest].append((split, rel))
            except (UnidentifiedImageError, OSError, ValueError) as exc:
                unreadable.append({"path": str(path.relative_to(ROOT)), "error": str(exc)[:250]})

    # Remove only duplicate copies in later splits, preserving train copies.
    # If duplicates occur within one split, preserve the first and skip subsequent copies.
    skip_relpaths = set()
    duplicate_report = []
    split_order = {"train": 0, "val": 1, "test": 2}

    for digest, entries in hash_map.items():
        if len(entries) <= 1:
            continue

        ordered = sorted(entries, key=lambda item: (split_order[item[0]], str(item[1]).lower()))
        keep_split, keep_rel = ordered[0]
        for duplicate_split, duplicate_rel in ordered[1:]:
            skip_relpaths.add(duplicate_rel)
            duplicate_report.append({
                "sha256": digest,
                "kept_split": keep_split,
                "kept_path": str(keep_rel),
                "removed_split": duplicate_split,
                "removed_path": str(duplicate_rel),
                "cross_split": keep_split != duplicate_split
            })

    # Copy original folder structure, omitting only duplicate files.
    copied_counts = {split: 0 for split in SPLITS}
    removed_counts = {split: 0 for split in SPLITS}
    for split in SPLITS:
        for path in (SOURCE / split).rglob("*"):
            if path.is_dir():
                continue
            rel = path.relative_to(SOURCE)
            target = DEST / rel
            if path.suffix.lower() in IMAGE_EXTS and rel in skip_relpaths:
                removed_counts[split] += 1
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
            if path.suffix.lower() in IMAGE_EXTS:
                copied_counts[split] += 1

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    with (REPORT_DIR / "removed_duplicates.csv").open("w", newline="", encoding="utf-8") as f:
        fields = ["sha256", "kept_split", "kept_path", "removed_split", "removed_path", "cross_split"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(duplicate_report)

    with (REPORT_DIR / "unreadable_images.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["path", "error"])
        writer.writeheader()
        writer.writerows(unreadable)

    summary = {
        "source_dataset": str(SOURCE),
        "clean_dataset": str(DEST),
        "copied_image_counts": copied_counts,
        "removed_duplicate_counts": removed_counts,
        "duplicate_files_removed": len(skip_relpaths),
        "duplicate_groups_found": sum(1 for entries in hash_map.values() if len(entries) > 1),
        "unreadable_images": len(unreadable),
        "policy": "Kept first copy by split priority train, val, test; removed later exact byte-identical copies only."
    }
    (REPORT_DIR / "cleanup_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\nCLEAN DATASET CREATED")
    print(f"Original (unchanged): {SOURCE}")
    print(f"Clean copy:           {DEST}")
    print("\nCopied image counts:", copied_counts)
    print("Removed duplicate counts:", removed_counts)
    print("Duplicate files removed:", len(skip_relpaths))
    print("Duplicate groups found:", summary["duplicate_groups_found"])
    print("Unreadable images:", len(unreadable))
    print(f"\nReports saved in: {REPORT_DIR}")
    print("\nNote: This removes exact byte-identical duplicates only.")
    print("It does not detect patient-level leakage or confirm near-duplicates.")


if __name__ == "__main__":
    main()
