"""Confirm the training-side pilot completed two rounds with fresh generation."""

import argparse
import hashlib
import json
from math import isfinite
from pathlib import Path

from PIL import Image


def read(path):
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("pilot", type=Path)
    args = parser.parse_args()
    run = args.pilot
    first = read(run / "generation1/views.json")
    second = read(run / "generation2/views.json")
    final = read(run / "post_round2/views.json")
    pose = lambda manifest: [item["target_c2w"] for item in manifest["views"]]
    assert pose(first) == pose(second) == pose(final)
    assert len(first["input_sparse_names"]) == 7
    assert len(first["views"]) > 0
    rows = []
    for index, manifest in enumerate((first, second), 1):
        batch = run / f"generation{index}"
        generation = read(batch / "generation.json")
        fitted = read(run / f"weighted{index}/fit.json")
        assert len(generation["views"]) == len(manifest["views"])
        assert fitted["updates"] == 20 and sum(fitted["draws"]["pseudo"].values()) == 6
        assert fitted["gaussian_nodes"] > 0 and fitted["mean_absolute_xyz_change"] > 0
        changes = []
        for item, measures in zip(manifest["views"], generation["views"]):
            assert measures["name"] == item["name"]
            path = batch / "generated" / (item["name"] + ".png")
            with Image.open(path) as im:
                im.load()
                assert im.mode == "RGB" and list(im.size) == manifest["size"]
            assert isfinite(measures["forward_seconds"])
            assert measures["mean_abs_rgb_change"] > 0 and measures["geoquery_correspondence_fraction"] > 0
            next_batch = run / ("generation2" if index == 1 else "post_round2")
            digest = lambda f: hashlib.sha256(f.read_bytes()).digest()
            changed = digest(batch / item["render"]) != digest(next_batch / item["render"])
            changes.append(changed)
        assert any(changes)
        coverage_changes = []
        next_manifest = second if index == 1 else final
        for before, after in zip(manifest["views"], next_manifest["views"]):
            assert before["name"] == after["name"]
            coverage_changes.append({"name": before["name"],
                                     "delta_low_alpha_fraction": after["low_alpha_fraction"] - before["low_alpha_fraction"],
                                     "delta_zero_alpha_fraction": after["zero_alpha_fraction"] - before["zero_alpha_fraction"]})
        rows.append({"round": index, "updated_virtual_renders": sum(changes),
                     "coverage_changes": coverage_changes, "generation": generation, "reconstruction": fitted})
    report = {"trained_with_rgb_count": len(first["registered_real_names"]),
              "unregistered": first["unregistered_sparse_names"], "rounds": rows}
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
