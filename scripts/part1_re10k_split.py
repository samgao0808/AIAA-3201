"""Freeze the Re10k-1 Part 1 split, removing exact RGB duplicates of test frames."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil

from PIL import Image


def rgb_digest(path):
    with Image.open(path) as image:
        return hashlib.sha256(image.convert("RGB").tobytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--count", type=int, default=64)
    args = parser.parse_args()
    source = args.source.resolve()
    with (source / "manifests/images.csv").open() as file:
        rows = list(csv.DictReader(file))
    test = [row["filename"] for row in rows if row["held_out_test"] == "1"]
    original = [row["filename"] for row in rows if row["full_train"] == "1"]
    hashes = {name: rgb_digest(source / "test/images" / name) for name in test}
    seen = set(hashes.values())
    clean = []
    for name in original:
        digest = rgb_digest(source / "full/images" / name)
        hashes[name] = digest
        if digest not in seen:
            clean.append(name)
            seen.add(digest)
    count = min(args.count, len(clean))
    if count < 2:
        raise ValueError("At least two training images are required")
    train = [clean[(len(clean) - 1) * i // (count - 1)] for i in range(count)]
    args.output.mkdir()
    for split, subset, names in (("train", "full", train), ("test", "test", test)):
        images = args.output / split
        images.mkdir()
        for name in names:
            shutil.copyfile(source / subset / "images" / name, images / name)
    shutil.copyfile(source / "reference/cameras.json", args.output / "cameras.json")
    summary = {
        "scene": "Re10k-1", "source": str(source), "image_size": [256, 256],
        "selection": "Even index spacing after removing RGB duplicates of heldout and earlier train images",
        "eligible_train_count": len(clean), "train": train, "test": test,
        "rgb_sha256": hashes,
    }
    (args.output / "split.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Prepared {len(train)} train and {len(test)} test frames; {len(clean)} eligible train")


if __name__ == "__main__":
    main()
