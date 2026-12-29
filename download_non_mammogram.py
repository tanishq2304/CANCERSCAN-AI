"""
Download diverse non-medical images from Wikimedia Commons for the
CancerScan AI breast-image-type validator.

Run from the project root:
    python download_non_mammogram.py --per-category 100

Output:
    datasets/breast_validator_web_negatives/images/
    datasets/breast_validator_web_negatives/downloads.csv

The CSV records source and license/attribution metadata.
"""

import argparse
import csv
import random
import re
import time
from io import BytesIO
from pathlib import Path

import requests
from PIL import Image, UnidentifiedImageError

API_URL = "https://commons.wikimedia.org/w/api.php"

SEARCH_TERMS = [
    "landscape nature photograph",
    "domestic animals photograph",
    "wildlife photograph",
    "cars automobiles photograph",
    "bicycles motorcycles photograph",
    "food fruit vegetables photograph",
    "buildings architecture photograph",
    "flowers plants photograph",
    "furniture household objects photograph",
    "sports equipment photograph",
    "beaches mountains rivers photograph",
    "kitchen appliances photograph",
    "clothing shoes accessories photograph",
    "bridges roads transport photograph",
    "insects birds photograph",
]


def safe_name(value):
    value = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._")
    return (value or "commons_image")[:100]


def search_commons(session, term, limit):
    params = {
        "action": "query",
        "format": "json",
        "generator": "search",
        "gsrsearch": term,
        "gsrnamespace": 6,
        "gsrlimit": min(limit, 50),
        "prop": "imageinfo",
        "iiprop": "url|extmetadata",
        "iiurlwidth": 768,
    }
    response = session.get(API_URL, params=params, timeout=30)
    response.raise_for_status()
    pages = response.json().get("query", {}).get("pages", {})
    results = []

    for page in pages.values():
        info_list = page.get("imageinfo", [])
        if not info_list:
            continue
        info = info_list[0]
        image_url = info.get("thumburl") or info.get("url")
        if not image_url:
            continue
        metadata = info.get("extmetadata", {})
        results.append({
            "title": page.get("title", ""),
            "page_url": "https://commons.wikimedia.org/?curid=" + str(page.get("pageid", "")),
            "image_url": image_url,
            "license": metadata.get("LicenseShortName", {}).get("value", ""),
            "artist": metadata.get("Artist", {}).get("value", ""),
            "credit": metadata.get("Credit", {}).get("value", ""),
        })
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="datasets/breast_validator_web_negatives")
    parser.add_argument("--per-category", type=int, default=100)
    parser.add_argument("--min-width", type=int, default=180)
    parser.add_argument("--min-height", type=int, default=180)
    parser.add_argument("--max-total", type=int, default=1200)
    args = parser.parse_args()

    output = Path(args.output)
    image_dir = output / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output / "downloads.csv"

    session = requests.Session()
    session.headers.update({
        "User-Agent": "CancerScanAI-BreastValidatorDataset/1.0 (educational project)"
    })

    rows = []
    seen_urls = set()
    if csv_path.exists():
        with csv_path.open("r", newline="", encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        seen_urls = {row.get("image_url", "") for row in rows}

    downloaded = len(list(image_dir.glob("*.jpg")))
    random.shuffle(SEARCH_TERMS)

    for term in SEARCH_TERMS:
        if downloaded >= args.max_total:
            break
        print(f"\nSearching: {term}")
        try:
            results = search_commons(session, term, args.per_category * 2)
        except Exception as exc:
            print("Search failed:", exc)
            continue

        random.shuffle(results)
        category_count = 0

        for item in results:
            if downloaded >= args.max_total or category_count >= args.per_category:
                break
            if item["image_url"] in seen_urls:
                continue

            try:
                response = session.get(item["image_url"], timeout=30)
                response.raise_for_status()
                image = Image.open(BytesIO(response.content))
                image.load()
                if image.width < args.min_width or image.height < args.min_height:
                    continue

                image = image.convert("RGB")
                filename = f"{downloaded + 1:05d}_{safe_name(item['title'])}.jpg"
                image.save(image_dir / filename, "JPEG", quality=92, optimize=True)

                rows.append({
                    "filename": filename,
                    "search_term": term,
                    **item,
                })
                seen_urls.add(item["image_url"])
                downloaded += 1
                category_count += 1
                print(f"Downloaded {downloaded}: {filename}")

            except (requests.RequestException, UnidentifiedImageError, OSError) as exc:
                print(f"Skipped {item['title']}: {exc}")
            except Exception as exc:
                print(f"Skipped {item['title']}: {exc}")

            time.sleep(0.15)

        with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
            fields = [
                "filename", "search_term", "title", "page_url", "image_url",
                "license", "artist", "credit"
            ]
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    print("\nFinished.")
    print("Images:", len(list(image_dir.glob("*.jpg"))))
    print("Image folder:", image_dir.resolve())
    print("Source/license CSV:", csv_path.resolve())


if __name__ == "__main__":
    main()
