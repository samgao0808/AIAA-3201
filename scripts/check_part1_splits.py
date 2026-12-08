"""Check that all selected RGB inputs are unique and disjoint from held-out views."""
import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image


def audit(path):
    manifest = json.loads((path / "split.json").read_text())
    digests = {}
    for subset in ("train", "test"):
        names = manifest[subset]
        if len(set(names)) != len(names):
            raise ValueError(f"Repeated image name in {path}/{subset}")
        actual = {item.name for item in (path / subset).iterdir() if item.is_file()}
        if actual != set(names):
            raise ValueError(f"Files do not match frozen list in {path}/{subset}")
        digests[subset] = {}
        for name in names:
            with Image.open(path / subset / name) as image:
                if list(image.size) != manifest["image_size"]:
                    raise ValueError(f"Unexpected image dimensions for {path}/{subset}/{name}")
                digest = hashlib.sha256(image.convert("RGB").tobytes()).hexdigest()
            digests[subset][name] = digest
    train, test = (set(digests[subset].values()) for subset in ("train", "test"))
    if train & test or len(train) != len(digests["train"]):
        raise ValueError(f"Duplicate training content or train/test overlap in {path}")
    return {"scene": manifest["scene"], "split": str(path.resolve()), "train": len(train),
            "test": len(digests["test"]), "unique_test": len(test), "train_test_overlap": 0,
            "decoded_rgb_sha256": digests}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("splits", nargs="+", type=Path)
    args = parser.parse_args()
    result = [audit(path) for path in args.splits]
    with args.output.open("x") as file:
        json.dump(result, file, indent=2)
        file.write("\n")
    for row in result:
        print({k: v for k, v in row.items() if k != "decoded_rgb_sha256"})


if __name__ == "__main__":
    main()
