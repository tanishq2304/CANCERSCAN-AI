from pathlib import Path
from collections import Counter, defaultdict
from PIL import Image, UnidentifiedImageError
import hashlib
import csv
import json

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "datasets" / "chest_xray_validator"
OUT_DIR = ROOT / "outputs" / "chest_xray_validator_audit"
SPLITS = ["train", "val", "test"]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
NEAR_DUPLICATE_THRESHOLD = 5


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def average_hash(image):
    image = image.convert("L").resize((8, 8), Image.Resampling.LANCZOS)
    pixels = list(image.getdata())
    avg = sum(pixels) / len(pixels)
    value = 0
    for pixel in pixels:
        value = (value << 1) | int(pixel >= avg)
    return value


def main():
    if not DATA_DIR.exists():
        raise SystemExit(f"Dataset folder not found: {DATA_DIR}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    records, unreadable = [], []
    split_counts, class_counts = {}, {}
    dimension_counts = defaultdict(Counter)

    for split in SPLITS:
        split_dir = DATA_DIR / split
        if not split_dir.exists():
            print(f"WARNING: missing split folder: {split_dir}")
            continue
        files = sorted(
            p for p in split_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        )
        split_counts[split] = len(files)
        class_counts[split] = Counter()
        print(f"Scanning {split}: {len(files)} images...")

        for path in files:
            class_name = path.parent.name
            class_counts[split][class_name] += 1
            try:
                with Image.open(path) as im:
                    im.load()
                    width, height = im.size
                    fmt = im.format or path.suffix.lower().lstrip(".")
                    ahash = average_hash(im)
                records.append({
                    "split": split, "class": class_name,
                    "path": str(path.relative_to(ROOT)),
                    "width": width, "height": height, "format": fmt,
                    "sha256": sha256_file(path), "ahash": ahash
                })
                dimension_counts[split][f"{width}x{height}"] += 1
            except (UnidentifiedImageError, OSError, ValueError) as exc:
                unreadable.append({
                    "split": split, "path": str(path.relative_to(ROOT)),
                    "error": str(exc)[:250]
                })

    exact_groups = defaultdict(list)
    for r in records:
        exact_groups[r["sha256"]].append(r)

    exact_rows, exact_cross_split_groups = [], 0
    for digest, group in exact_groups.items():
        if len(group) > 1:
            split_names = sorted({x["split"] for x in group})
            if len(split_names) > 1:
                exact_cross_split_groups += 1
            for item in group:
                exact_rows.append({
                    "sha256": digest,
                    "cross_split": len(split_names) > 1,
                    "splits_in_group": ",".join(split_names),
                    "split": item["split"], "class": item["class"],
                    "path": item["path"]
                })

    with (OUT_DIR / "exact_duplicates.csv").open("w", newline="", encoding="utf-8") as f:
        fields = ["sha256", "cross_split", "splits_in_group", "split", "class", "path"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(exact_rows)

    near_rows = []
    by_split = {s: [r for r in records if r["split"] == s] for s in SPLITS}
    for split_a, split_b in [("train", "val"), ("train", "test"), ("val", "test")]:
        print(f"Checking possible near-duplicates: {split_a} vs {split_b}...")
        for a in by_split[split_a]:
            for b in by_split[split_b]:
                if a["sha256"] == b["sha256"]:
                    continue
                distance = (a["ahash"] ^ b["ahash"]).bit_count()
                if distance <= NEAR_DUPLICATE_THRESHOLD:
                    near_rows.append({
                        "split_a": split_a, "class_a": a["class"], "path_a": a["path"],
                        "split_b": split_b, "class_b": b["class"], "path_b": b["path"],
                        "ahash_hamming_distance": distance
                    })

    with (OUT_DIR / "possible_near_duplicates.csv").open("w", newline="", encoding="utf-8") as f:
        fields = ["split_a", "class_a", "path_a", "split_b", "class_b", "path_b",
                  "ahash_hamming_distance"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(sorted(near_rows, key=lambda x: x["ahash_hamming_distance"]))

    with (OUT_DIR / "unreadable_images.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["split", "path", "error"])
        writer.writeheader()
        writer.writerows(unreadable)

    dimensions = {s: dict(c.most_common()) for s, c in dimension_counts.items()}
    summary = {
        "image_counts_by_split": split_counts,
        "class_counts_by_split": {s: dict(c) for s, c in class_counts.items()},
        "dimension_counts_by_split": dimensions,
        "readable_images": len(records),
        "unreadable_images": len(unreadable),
        "exact_duplicate_groups": sum(len(g) > 1 for g in exact_groups.values()),
        "exact_duplicate_groups_crossing_splits": exact_cross_split_groups,
        "possible_near_duplicate_pairs_across_splits": len(near_rows),
        "near_duplicate_method": "64-bit average hash; candidates require manual inspection",
        "near_duplicate_hamming_threshold": NEAR_DUPLICATE_THRESHOLD
    }
    (OUT_DIR / "audit_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n========== DATASET AUDIT SUMMARY ==========")
    print("Image counts:", split_counts)
    print("Class counts:", {s: dict(c) for s, c in class_counts.items()})
    print("Unreadable images:", len(unreadable))
    print("Exact duplicate groups:", summary["exact_duplicate_groups"])
    print("Exact duplicate groups crossing splits:", exact_cross_split_groups)
    print("Possible near-duplicate pairs across splits:", len(near_rows))
    print("Image dimensions:", dimensions)
    print(f"\nReports saved in: {OUT_DIR}")
    print("Near-duplicate matches are candidates, not proof of leakage.")


if __name__ == "__main__":
    main()
