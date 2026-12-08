"""Freeze full and 1/30 sparse input on the original Re10k-1 sequence."""
import argparse
import csv
import json
from pathlib import Path
import shutil

from part1_re10k_split import rgb_digest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    source = args.source.resolve()
    with (source / "manifests/images.csv").open() as handle:
        records = sorted(csv.DictReader(handle), key=lambda row: int(row["frame_id"]))
    original = [r["filename"] for r in records]
    test = [r["filename"] for r in records if r["held_out_test"] == "1"]
    train = [r["filename"] for r in records if r["full_train"] == "1"]
    paths = {name: source / subset / "images" / name
             for subset, names in (("test", test), ("full", train)) for name in names}
    hashes = {name: rgb_digest(path) for name, path in paths.items()}
    seen = {hashes[name] for name in test}
    sparse = []
    for name in original[1::30]:
        if hashes[name] not in seen:
            sparse.append(name)
            seen.add(hashes[name])
    extra = []
    for name in train:
        if hashes[name] not in seen:
            extra.append(name)
            seen.add(hashes[name])
    full = sorted(sparse + extra)
    args.output.mkdir()
    for mode, names in (("test", test), ("full/images", full), ("sparse/images", sparse)):
        directory = args.output / mode
        directory.mkdir(parents=True)
        for name in names:
            (directory / name).symlink_to(paths[name])
    shutil.copyfile(source / "reference/cameras.json", args.output / "cameras.json")
    result = {"scene": "Re10k-1", "source": str(source), "image_size": [256, 256],
              "train": full, "sparse": sparse, "test": test, "original_order": original,
              "sparse_offset_zero_based": 1, "sparse_stride": 30, "rgb_sha256": hashes,
              "selection": "Freeze the existing holdout; pick 1::30 in original order; remove exact test RGB "
                           "and duplicate content. Full retains all eligible unique RGB, prioritizing sparse representatives."}
    (args.output / "split.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"Re10k-1: {len(original)} original, {len(full)} full, {len(sparse)} sparse, {len(test)} test")


if __name__ == "__main__":
    main()
