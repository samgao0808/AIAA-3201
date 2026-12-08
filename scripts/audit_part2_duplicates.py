"""Audit content overlap and compare identical-name Part 2 test results."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean

from PIL import Image, ImageDraw

METRICS = ("psnr", "ssim", "lpips_vgg")


def describe(path, pose):
    raw = hashlib.sha256(path.read_bytes()).hexdigest()
    with Image.open(path) as image:
        rgb = hashlib.sha256(image.convert("RGB").tobytes()).hexdigest()
    return {"name": path.name, "frame_id": pose["cam_id"], "file_sha256": raw,
            "rgb_sha256": rgb, "cam_quat": pose["cam_quat"], "cam_trans": pose["cam_trans"]}


def score(run):
    path = run / "heldout_evaluation.json"
    if path.exists():
        return {row["name"]: row for row in json.loads(path.read_text())["views"]}
    return {}


def averages(rows, names):
    return {key: mean(rows[name][key] for name in names) for key in METRICS} if names else {}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("sparse", type=Path)
    parser.add_argument("relative", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--relative-eval", type=Path)
    args = parser.parse_args()
    args.output.mkdir()
    poses = {r["image_name"]: r for r in json.loads((args.data / "reference/cameras.json").read_text())}
    views = {}
    for subset in ("full", "sparse", "test"):
        names = (args.data / "manifests" / f"{subset}.txt").read_text().splitlines()
        views[subset] = [describe(args.data / subset / "images" / n, poses[n]) for n in names]
    test_names = [r["name"] for r in views["test"]]
    pairs = []
    report = {}
    scores = {}
    experiments = {
        "old_full6": (args.baseline, "full", args.baseline),
        "old_sparse5": (args.sparse, "sparse", args.sparse),
        "new_full13": (args.relative, "full", args.relative_eval or args.relative),
    }
    for label, (run, subset, evaluated) in experiments.items():
        metadata = json.loads((run / "metadata.json").read_text())
        keyframes = {f["info"]["name"] for f in metadata["keyframes"]}
        matching = [(tr, te) for tr in views[subset] for te in views["test"] if tr["rgb_sha256"] == te["rgb_sha256"]]
        pairs.extend({"run": label, "train": tr, "test": te, "same_file": tr["file_sha256"] == te["file_sha256"],
                      "registered_keyframe": tr["name"] in keyframes} for tr, te in matching)
        shared = {te["name"] for _, te in matching}
        unique_test = [name for name in test_names if name not in shared]
        rows = score(evaluated)
        scores[label] = rows
        if rows and set(rows) != set(test_names):
            raise ValueError(f"Unexpected evaluation test set for {label}")
        report[label] = {
            "source": str(run), "evaluation": str(evaluated), "input_count": len(views[subset]),
            "keyframes": sorted(keyframes),
            "shared_train_images": sorted({tr["name"] for tr, _ in matching}),
            "shared_test_images": sorted(shared),
            "shared_keyframe_images": sorted({tr["name"] for tr, _ in matching if tr["name"] in keyframes}),
            "clean_test_names": unique_test, "clean_test_count": len(unique_test),
            "all_means": averages(rows, test_names) if rows else None,
            "clean_means": averages(rows, unique_test) if rows else None,
        }
    common_clean = report["new_full13"]["clean_test_names"]
    for label, run_report in report.items():
        run_report["common_clean_count"] = len(common_clean)
        run_report["common_clean_means"] = averages(scores[label], common_clean) if scores[label] else None
    (args.output / "duplicate_pairs.json").write_text(json.dumps(pairs, indent=2) + "\n")
    (args.output / "audit.json").write_text(json.dumps(report, indent=2) + "\n")
    old = score(args.baseline)
    new = score(args.relative_eval) if args.relative_eval else {}
    if not new:
        return
    comparison = {}
    for label, names in (("all_35", test_names), ("content_disjoint", common_clean)):
        comparison[label] = {
            "count": len(names),
            "old": averages(old, names), "new": averages(new, names),
            "mean_delta": {key: mean(new[n][key] - old[n][key] for n in names) for key in METRICS},
            "new_better_count": {
                key: sum((new[n][key] - old[n][key]) * (-1 if key == "lpips_vgg" else 1) > 0
                         for n in names) for key in METRICS
            },
        }
    (args.output / "comparison.json").write_text(json.dumps(comparison, indent=2) + "\n")
    with (args.output / "per_view.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["name", "content_disjoint"] + [
            f"{group}_{key}" for key in METRICS for group in ("old", "new", "delta")
        ])
        for name in test_names:
            writer.writerow([name, name in report["new_full13"]["clean_test_names"]] + [
                value for key in METRICS for value in (old[name][key], new[name][key], new[name][key] - old[name][key])
            ])
    clean = report["new_full13"]["clean_test_names"]
    if clean:
        names = [clean[(len(clean) - 1) * i // 3] for i in range(4)]
        sheet = Image.new("RGB", (4 * 256, 3 * 276), (24, 24, 24))
        draw = ImageDraw.Draw(sheet)
        for col, name in enumerate(names):
            paths = [args.data / "test/images" / name, args.baseline / "heldout" / name,
                     args.relative_eval / "heldout" / name]
            for row, (label, path) in enumerate(zip(("Reference", "6 keyframes", "13 keyframes"), paths)):
                with Image.open(path) as image:
                    sheet.paste(image.convert("RGB"), (col * 256, row * 276 + 20))
                draw.text((col * 256 + 5, row * 276 + 3), f"{label}  {name}", fill="white")
        sheet.save(args.output / "part2_comparison.png")


if __name__ == "__main__":
    main()
