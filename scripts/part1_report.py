"""Summarize finished Part 1 runs with camera and novel-view comparisons."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw


def load(path):
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("runs", nargs="+", type=Path)
    args = parser.parse_args()
    args.output.mkdir()
    table, experiments = [], []
    seen = set()
    for run in args.runs:
        total = load(run / "total.json")
        split_path = Path(total["split"])
        split = load(split_path / "split.json")
        init = load(Path(total["initialization"]) / "init.json")
        pose = load(run / "pose.json")
        test = load(run / "heldout.json")
        train = load(run / "train_runtime.json")
        method = init["method"]
        key = (split["scene"], method)
        if key in seen:
            raise ValueError(f"Duplicate result for {key}")
        seen.add(key)
        row = {
            "scene": split["scene"], "initialization": method, "input_count": len(split["train"]),
            "registered": pose["num_registered"], "test_count": test["test_count"],
            "steps": total["iterations"], "init_seconds": init["init_seconds"],
            "init_device": init.get("gpu", f"CPU ({init.get('threads', '?')} threads)"),
            "init_point_count": init["point_count"], "init_forward_seconds": init.get("forward_seconds"),
            "init_inference_width": init.get("inference_size", [None, None])[0],
            "init_inference_height": init.get("inference_size", [None, None])[1],
            "train_seconds": train["train_seconds"],
            "train_peak_allocated_gib": train["peak_allocated_GiB"],
            "train_peak_reserved_gib": train["peak_reserved_GiB"],
            "init_peak_allocated_gib": init.get("peak_allocated_GiB"),
            "init_peak_reserved_gib": init.get("peak_reserved_GiB"),
            "eval_seconds": test.get("eval_seconds"),
            "eval_peak_allocated_gib": test.get("peak_allocated_GiB"),
            "eval_peak_reserved_gib": test.get("peak_reserved_GiB"),
            "total_compute_seconds": total["total_compute_seconds_excluding_queue_and_setup"],
            "ate_rmse_reference_units": pose["ate_rmse"], "rotation_median_deg": pose["rotation_median_deg"],
            **test["means"], "run": str(run.resolve()),
        }
        table.append(row)
        experiments.append((row, run, split_path, split))
    with (args.output / "part1_table.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=table[0])
        writer.writeheader()
        writer.writerows(table)
    for scene in sorted({r["scene"] for r in table}):
        selected = [experiment for experiment in experiments if experiment[0]["scene"] == scene]
        split_path, split = selected[0][2:]
        if any(e[3]["test"] != split["test"] or e[3]["train"] != split["train"]
               or e[0]["steps"] != selected[0][0]["steps"] for e in selected):
            raise ValueError(f"Unmatched inputs or budget for {scene}")
        scores = {}
        for row, run, _, _ in selected:
            views = load(run / "heldout.json")["views"]
            if [v["name"] for v in views] != split["test"]:
                raise ValueError(f"Unexpected held-out views for {run}")
            scores[row["initialization"]] = {v["name"]: v for v in views}
        if "COLMAP" in scores and len(scores) > 1:
            metrics = ("psnr", "ssim", "lpips_vgg")
            methods = ["COLMAP", *(name for name in scores if name != "COLMAP")]
            header = ["name"] + [f"{m}_{k}" for m in methods for k in metrics]
            header += [f"{m}_minus_COLMAP_{k}" for m in methods[1:] for k in metrics]
            omega_pair = "vggt-omega" in scores and "vggt" in scores
            if omega_pair:
                header += [f"vggt-omega_minus_vggt_{k}" for k in metrics]
            comparisons = {}
            with (args.output / f"{scene}_per_view.csv").open("w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(header)
                for name in split["test"]:
                    values = [name] + [scores[m][name][k] for m in methods for k in metrics]
                    values += [scores[m][name][k] - scores["COLMAP"][name][k]
                               for m in methods[1:] for k in metrics]
                    if omega_pair:
                        values += [scores["vggt-omega"][name][k] - scores["vggt"][name][k] for k in metrics]
                    writer.writerow(values)
            pairs = [(method, "COLMAP") for method in methods[1:]]
            if omega_pair:
                pairs.append(("vggt-omega", "vggt"))
            for method, baseline in pairs:
                diffs = {k: [scores[method][name][k] - scores[baseline][name][k]
                             for name in split["test"]] for k in metrics}
                key = method if baseline == "COLMAP" else f"{method}_vs_{baseline}"
                comparisons[key] = {
                    "heldout_count": len(split["test"]),
                    f"mean_delta_vs_{baseline.lower()}": {k: mean(v) for k, v in diffs.items()},
                    f"better_count_vs_{baseline.lower()}": {
                        k: sum(d < 0 if k == "lpips_vgg" else d > 0 for d in v) for k, v in diffs.items()
                    },
                }
            (args.output / f"{scene}_paired_summary.json").write_text(json.dumps(comparisons, indent=2) + "\n")
        n = len(split["test"])
        names = [split["test"][(n - 1) * i // 2] for i in range(3)]
        width, height = split["image_size"]
        row_height = height + 23
        sheet = Image.new("RGB", (width * len(names), row_height * (len(selected) + 1)), (24, 24, 24))
        draw = ImageDraw.Draw(sheet)
        for col, name in enumerate(names):
            sources = [("Reference", split_path / "test" / name)]
            sources += [(row["initialization"], run / "heldout" / name) for row, run, _, _ in selected]
            for line, (label, source) in enumerate(sources):
                with Image.open(source) as image:
                    sheet.paste(image.convert("RGB"), (col * width, line * row_height + 23))
                draw.text((col * width + 5, line * row_height + 4), f"{label} | {name}", fill="white")
        sheet.save(args.output / f"{scene}_same_views.png")
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
        for row, run, _, _ in selected:
            with (run / "convergence.csv").open() as file:
                data = list(csv.DictReader(file))
            loss = [float(d["training_loss"]) for d in data]
            smooth = [sum(loss[max(0, i - 9):i + 1]) / min(i + 1, 10) for i in range(len(loss))]
            for ax, key, axis_label in zip(axes, ("step", "wall_seconds"), ("3DGS step", "3DGS elapsed seconds")):
                ax.plot([float(d[key]) for d in data], smooth, label=row["initialization"])
                ax.set(xlabel=axis_label, ylabel="Training loss (10 logged samples)")
                ax.grid(alpha=.2)
        axes[0].legend()
        fig.suptitle(scene)
        fig.savefig(args.output / f"{scene}_convergence.png", dpi=160)
        plt.close(fig)


if __name__ == "__main__":
    main()
