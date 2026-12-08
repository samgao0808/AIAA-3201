"""Summarize frozen i3dgs full/sparse runs, including explicit failure rows."""
import argparse
import csv
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "baseline/teammate"))
from eval_geometry import align_sim3


METRICS = ("psnr", "ssim", "lpips_vgg")


def load(path):
    return json.loads(path.read_text()) if path.exists() else {}


def pose_common(poses):
    if not all(poses):
        return [], [None, None], "Missing aligned pose output"
    positions = [{p["name"]: p for p in pose["trajectory"]} for pose in poses]
    names = sorted(positions[0].keys() & positions[1].keys())
    if len(names) < 3:
        return names, [None, None], "Fewer than three common registered cameras"
    rmses = []
    for points in positions:
        estimated = np.array([points[n]["estimated"] for n in names])
        reference = np.array([points[n]["reference"] for n in names])
        singular = [np.linalg.svd(x-x.mean(0), compute_uv=False) for x in (estimated, reference)]
        if any(s[0] <= 1e-7 or s[1] / s[0] < 1e-3 for s in singular):
            return names, [None, None], "Common centers are coincident or nearly collinear"
        scale, rot, translation, _ = align_sim3(estimated, reference)
        aligned = scale * estimated @ rot.T + translation
        rmses.append(float(np.sqrt(np.mean(np.sum((aligned-reference)**2, axis=1)))))
    return names, rmses, None


def geometry(split, runs, poses, output, *, closeup=False):
    fig, axes = plt.subplots(1, 2, figsize=(10, 5), layout="constrained", squeeze=False)
    axes = axes[0]
    reference = np.array([p["cam_trans"] for p in load(split / "cameras.json")])
    center = reference.mean(0)
    _, _, vh = np.linalg.svd(reference-center, full_matrices=False)
    plane = vh[:2].T
    trajectory = (reference-center) @ plane
    if closeup:
        margin = .75 * np.ptp(trajectory, axis=0).max()
        lower = trajectory.min(axis=0) - margin
        upper = trajectory.max(axis=0) + margin
        fig.suptitle("Shared view: reference trajectory bounds + 75% of its longest projected span")
        summary = {"margin_fraction": .75, "margin_reference_units": float(margin),
                   "center": center.tolist(), "plane": plane.tolist(),
                   "bounds_pc1_pc2": [lower.tolist(), upper.tolist()], "modes": {}}
    for mode, run, pose, ax in zip(("full", "sparse"), runs, poses, axes):
        ax.plot(*trajectory.T, color="black", alpha=.65, label="Reference trajectory")
        path = run / "geometry_sample.npz"
        if pose and path.is_file():
            with np.load(path) as cloud:
                xyz = pose["scale"] * cloud["xyz"] @ np.array(pose["rotation"]).T + pose["translation"]
                points = (xyz-center) @ plane
                shown = np.ones(len(points), dtype=bool)
                if closeup:
                    shown = np.isfinite(points).all(axis=1) & (points >= lower).all(axis=1) & (points <= upper).all(axis=1)
                    excluded = len(points) - int(shown.sum())
                    summary["modes"][mode] = {"sampled": len(points), "shown": int(shown.sum()),
                                              "excluded": excluded, "excluded_fraction": excluded / len(points)}
                    ax.text(.02, .98, f"Outside view: {excluded:,}/{len(points):,} ({excluded/len(points):.1%})",
                            transform=ax.transAxes, ha="left", va="top", fontsize=9,
                            bbox={"facecolor": "white", "alpha": .9, "edgecolor": "none"}, zorder=5)
                ax.scatter(*points[shown].T, c=cloud["colors"][shown], s=1, alpha=.45, rasterized=True)
            aligned = np.array([r["aligned"] for r in pose["trajectory"]])
            if closeup:
                estimated = np.array([r["estimated"] for r in pose["trajectory"]])
                mapped = pose["scale"] * estimated @ np.array(pose["rotation"]).T + pose["translation"]
                np.testing.assert_allclose(mapped, aligned, rtol=1e-9, atol=1e-9)
                summary["modes"][mode]["sim3_camera_check_max_abs_error"] = float(np.abs(mapped-aligned).max())
            registered = (aligned-center) @ plane
            ax.scatter(*registered.T, s=12, color="#0072b2", label="Registered camera", zorder=4)
        else:
            ax.text(.5, .97, "Aligned geometry unavailable", transform=ax.transAxes, ha="center", va="top")
        ax.set_title(mode)
        ax.set_aspect("equal")
        ax.legend(loc="lower left", fontsize="small")
    if closeup:
        xlim, ylim = zip(lower, upper)
        output.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
    else:
        xlim = (min(ax.get_xlim()[0] for ax in axes), max(ax.get_xlim()[1] for ax in axes))
        ylim = (min(ax.get_ylim()[0] for ax in axes), max(ax.get_ylim()[1] for ax in axes))
    for ax in axes:
        ax.set(xlim=xlim, ylim=ylim, xlabel="Reference trajectory PC1", ylabel="Reference trajectory PC2")
    fig.savefig(output, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("group", nargs="+", help="Split directory, full run and sparse run, repeated by scene")
    parser.add_argument("--geometry-closeups-only", action="store_true")
    args = parser.parse_args()
    if len(args.group) % 3:
        parser.error("Each scene needs a split and two run directories")
    args.output.mkdir()
    rows = []
    for index in range(0, len(args.group), 3):
        split, *runs = map(Path, args.group[index:index+3])
        manifest = load(split / "split.json")
        scene = manifest["scene"]
        poses = [load(run / "pose.json") for run in runs]
        geometry(split, runs, poses, args.output / f"{scene}_geometry_closeup.png", closeup=True)
        if args.geometry_closeups_only:
            continue
        common, common_ate, common_reason = pose_common(poses)
        scores = []
        for i, (mode, run) in enumerate(zip(("full", "sparse"), runs)):
            train = load(run / "smoke_summary.json")
            diag = load(run / "reconstruction_diagnostics.json")
            evaluate = load(run / "heldout.json")
            names = [r["name"] for r in evaluate.get("views", [])]
            if evaluate and names != manifest["test"]:
                raise ValueError(f"Holdout mismatch in {run}")
            keyframes = load(run / "metadata.json").get("keyframes", [])
            error = diag.get("error")
            error_file = run / "evaluation_error.txt"
            if not evaluate and not error and error_file.exists():
                error = error_file.read_text().strip().splitlines()[-1:]
                error = error[0] if error else None
            registered = train.get("registered_keyframes", diag.get("registered_keyframes", len(keyframes)))
            rows.append({
                "scene": scene, "mode": mode,
                "status": "evaluated" if evaluate else ("evaluation_unavailable" if train else "failed"),
                "failure": error,
                "input_count": len(manifest["train" if mode == "full" else "sparse"]),
                "registered_keyframes": registered,
                "keyframe_fraction": registered / len(manifest["train" if mode == "full" else "sparse"]),
                "leaf_gaussians": train.get("exported_leaf_gaussians"),
                "test_count": evaluate.get("test_count"),
                "ate_all_registered": poses[i].get("ate_rmse"),
                "common_registered_count": len(common),
                "ate_common_registered": common_ate[i],
                "ate_common_unavailable_reason": common_reason,
                "reconstruction_seconds": train.get("wall_seconds_including_initialization", diag.get("attempt_seconds")),
                "peak_allocated_gib": train.get("torch_peak_allocated_gib", diag.get("peak_allocated_gib")),
                "peak_reserved_gib": train.get("torch_peak_reserved_gib", diag.get("peak_reserved_gib")),
                "eval_seconds": evaluate.get("eval_seconds"),
                "black_pixel_fraction": evaluate.get("means", {}).get("black_pixel_fraction"),
                **{k: evaluate.get("means", {}).get(k) for k in METRICS},
            })
            scores.append({r["name"]: r for r in evaluate.get("views", [])})
        with (args.output / f"{scene}_per_view.csv").open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["name", *(f"{m}_{k}" for m in ("full", "sparse") for k in METRICS)])
            for name in manifest["test"]:
                writer.writerow([name, *(s.get(name, {}).get(k) for s in scores for k in METRICS)])
        common_report = {"fit_and_score_frames": common, "count": len(common),
                         "unavailable_reason": common_reason,
                         "alignment": "Separate positive Sim(3) fitted and scored on the same common centers",
                         "degeneracy": "At least three centers, leading singular value > 1e-7, second/first >= 1e-3",
                         "small_sample_caveat": "Three or few centers constrain and score the same fit"}
        (args.output / f"{scene}_common_cameras.json").write_text(json.dumps(common_report, indent=2) + "\n")
        width, height = manifest["image_size"]
        panel = Image.new("RGB", (3*width, 3*(height+22)), (24, 24, 24))
        draw = ImageDraw.Draw(panel)
        test = manifest["test"]
        for col, name in enumerate((test[0], test[len(test)//2], test[-1])):
            for row, (mode, directory) in enumerate(zip(("reference", "full", "sparse"),
                    (split/"test", *(r/"heldout" for r in runs)))):
                y = row*(height+22)
                draw.text((col*width+4, y+4), f"{mode} {name}", fill="white")
                if (directory/name).exists():
                    with Image.open(directory/name) as image:
                        panel.paste(image.convert("RGB"), (col*width, y+22))
                else:
                    draw.text((col*width+10, y+height//2), "No valid render", fill="white")
        panel.save(args.output / f"{scene}_same_views.png")
        available = [score for score in scores if score]
        if available:
            # Worst per available mode by PSNR; break ties by frozen list order.
            worst = [(mode, min(test, key=lambda n: score[n]["psnr"]))
                     for mode, score in zip(("full", "sparse"), scores) if score]
            failures = Image.new("RGB", (3*width, len(worst)*(height+22)), (24, 24, 24))
            labels = ImageDraw.Draw(failures)
            for row, (source_mode, name) in enumerate(worst):
                y = row*(height+22)
                for col, (label, directory) in enumerate(zip(("reference", "full", "sparse"),
                        (split/"test", *(r/"heldout" for r in runs)))):
                    labels.text((col*width+4, y+4), f"{source_mode} min PSNR | {label} {name}", fill="white")
                    path = directory/name
                    if path.exists():
                        with Image.open(path) as image:
                            failures.paste(image.convert("RGB"), (col*width, y+22))
                    else:
                        labels.text((col*width+10, y+height//2), "No valid render", fill="white")
            failures.save(args.output / f"{scene}_worst_psnr.png")
        geometry(split, runs, poses, args.output / f"{scene}_geometry.png")
    if args.geometry_closeups_only:
        return
    with (args.output / "part2_table.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
