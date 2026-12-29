import os
from collections import Counter

ROOT = r"C:\Users\tanis\Downloads\chest_xray"

extensions = Counter()
folders = Counter()
annotation_files = []

annotation_extensions = {
    ".txt", ".xml", ".json", ".csv",
    ".yaml", ".yml", ".npy"
}

for root, dirs, files in os.walk(ROOT):

    for file in files:

        path = os.path.join(root, file)

        ext = os.path.splitext(file)[1].lower()

        extensions[ext] += 1

        folders[os.path.relpath(root, ROOT)] += 1

        if ext in annotation_extensions:
            annotation_files.append(path)

print("\n========== IMAGE FORMATS ==========")

for ext, count in extensions.most_common():
    print(ext, ":", count)

print("\n========== FOLDER COUNTS ==========")

for folder, count in folders.items():
    print(folder, ":", count)

print("\n========== ANNOTATION FILES ==========")

if annotation_files:

    for file in annotation_files[:100]:
        print(file)

else:
    print("No annotation files found.")

print("\nTotal annotation files:", len(annotation_files))