"""Build a training-only visual audit of the two GeoQuery feedback rounds."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("pilot", type=Path)
    parser.add_argument("image", type=Path)
    args = parser.parse_args()
    root = args.pilot
    first = root / "generation1"
    second = root / "generation2"
    after2 = root / "post_round2"
    manifests = [json.loads((folder / "views.json").read_text()) for folder in (first, second, after2)]
    n = len(manifests[0]["views"])
    figure, axes = plt.subplots(2 * n, 5, figsize=(10, 2 * n * 2), squeeze=False, constrained_layout=True)
    for index in range(2):
        before, after = (first, second) if index == 0 else (second, after2)
        for row, (entry, newer) in enumerate(zip(manifests[index]["views"], manifests[index + 1]["views"])):
            name = entry["name"]
            assert name == newer["name"]
            paths = (before / entry["reference_image"], before / entry["render"],
                     before / "generated" / (name + ".png"),
                     root / f"weighted{index + 1}" / (name + "_confidence.png"),
                     after / newer["render"])
            titles = ("Real input (different camera)", "Before update", "GeoQuery output", "Confidence", "Updated render")
            for column, (path, title) in enumerate(zip(paths, titles)):
                axis = axes[index * n + row, column]
                with Image.open(path) as image:
                    axis.imshow(image, cmap="gray", vmin=0, vmax=255)
                axis.set_xticks([])
                axis.set_yticks([])
                for spine in axis.spines.values():
                    spine.set_visible(False)
                if index == 0 and row == 0:
                    axis.set_title(title)
                if column == 0:
                    axis.set_ylabel(f"Round {index + 1}\n{name}")
    figure.savefig(args.image, dpi=120)
    plt.close(figure)


if __name__ == "__main__":
    main()
