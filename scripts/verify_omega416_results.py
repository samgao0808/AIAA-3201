"""Verify the frozen Part 1 protocol and all rendered images in the four-method report."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

from PIL import Image

METHODS = ("COLMAP", "vggt", "vggt-omega", "da3-base")
COUNTS = {"Re10k-1": 35, "Waymo-405841": 25, "Dl3dv-2": 39}
METRICS = ("psnr", "ssim", "lpips_vgg")


def read(path):
    return json.loads(path.read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    report = args.report
    with (report / "part1_table.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    require(len(rows) == 12, "Expected twelve rows")
    require({(r["scene"], r["initialization"]) for r in rows} ==
            {(scene, method) for scene in COUNTS for method in METHODS}, "Incorrect method/scene coverage")
    counts = {"total": 0, "vggt-omega": 0}
    splits = {}
    for row in rows:
        run = Path(row["run"])
        scene, method = row["scene"], row["initialization"]
        total = read(run / "total.json")
        split_path = Path(total["split"]) / "split.json"
        split = read(split_path)
        require(split == splits.setdefault(scene, split), f"Split mismatch in {run}")
        require(hashlib.sha256(split_path.read_bytes()).hexdigest() == total["split_sha256"],
                f"Split checksum mismatch in {run}")
        init = read(Path(total["initialization"]) / "init.json")
        require(init["method"] == method and init["input_count"] == len(split["train"]) == 64
                and sorted(init["registered"]) == sorted(split["train"]), f"Input mismatch in {run}")
        require(total["iterations"] == 2000 and total["seed"] == 0, f"Training protocol mismatch in {run}")
        with (run / "convergence.csv").open() as stream:
            convergence = list(csv.DictReader(stream))
        require([int(r["step"]) for r in convergence] == [1, *range(10, 2001, 10)],
                f"Missing training steps in {run}")
        score = read(run / "heldout.json")
        names = [view["name"] for view in score["views"]]
        require(score["test_count"] == len(names) == COUNTS[scene]
                and names == split["test"], f"Test list mismatch in {run}")
        require(set(names) == {p.name for p in (run / "heldout").glob("*.png")}, f"Missing or extra renders in {run}")
        for view in score["views"]:
            require(all(math.isfinite(view[m]) for m in METRICS), f"Nonfinite metric in {run}")
            with Image.open(run / "heldout" / view["name"]) as image:
                require(image.format == "PNG" and list(image.size) == split["image_size"],
                        f"Image format or size mismatch in {run}")
                image.load()
        counts["total"] += len(names)
        if method == "vggt-omega":
            counts[method] += len(names)
    require(counts == {"total": 396, "vggt-omega": 99}, f"Unexpected render counts: {counts}")
    (report / "validation.json").write_text(json.dumps({"runs": len(rows), "renders": counts}, indent=2) + "\n")
    print(counts)


if __name__ == "__main__":
    main()
