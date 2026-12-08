"""Verify the frozen Re10k-1 evaluations and render the planned comparisons."""
import csv
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import mean
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image


METRICS = ("psnr", "ssim", "lpips_vgg", "black_pixel_fraction")
LABELS = ("A30", "B30", "B2000", "C-native", "C2000")
CONTRASTS = (("B30", "A30"), ("B2000", "B30"), ("C2000", "C-native"), ("C2000", "B2000"))


def read(path):
    return json.loads(path.read_text())


def write_csv(path, fields, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def verify_images(directory, names, size):
    assert {p.name for p in directory.glob("*.png")} == set(names)
    for name in names:
        with Image.open(directory / name) as image:
            image.load()
            assert image.size == size and image.mode == "RGB", (directory, name, image.size, image.mode)


def read_evaluation(directory, names, size):
    data = read(directory / "heldout.json")
    assert data["test_count"] == len(names) and data["mode"] == "full"
    assert [r["name"] for r in data["views"]] == names
    for metric in METRICS:
        values = [r[metric] for r in data["views"]]
        assert all(map(isfinite, values))
        assert isclose(mean(values), data["means"][metric], abs_tol=1e-10)
    assert data["stock_projection_delta"] < 1 / 255
    assert data["stock_projection_mean_delta"] < 1e-5
    verify_images(directory / "heldout", names, size)
    return data


def metadata(directory):
    frames = read(directory / "metadata.json")["keyframes"]
    return {frame["info"]["name"]: (frame["Rt"], frame["f"]) for frame in frames}


def max_pose_delta(first, second):
    pairs = ((a, b) for name in first.keys() & second.keys()
             for row_a, row_b in zip(first[name][0], second[name][0])
             for a, b in zip(row_a, row_b))
    return max(abs(a - b) for a, b in pairs)


def plot_steps(output, stage_rows):
    figure, axes = plt.subplots(1, 3, figsize=(11, 3.2), constrained_layout=True)
    colors = {"A": "#646b75", "B": "#185ea6", "C": "#ba571d"}
    for axis, metric, title in zip(axes, METRICS, ("PSNR (dB)", "SSIM", "LPIPS-VGG")):
        for labels in (("A30",), ("B30", "B2000"), ("C-native", "C2000")):
            points = [(stage_rows[label]["updates"], stage_rows[label][metric]) for label in labels]
            x, y = zip(*points)
            axis.plot(x, y, color=colors[labels[0][0]], label=labels[0][0],
                      marker="x" if labels[0] == "A30" else "o", linewidth=1.2)
        axis.set_xscale("log")
        axis.set_xlabel("Total Gaussian optimizer updates")
        axis.set_ylabel(title)
        axis.grid(alpha=.2)
    axes[0].legend(frameon=False)
    figure.savefig(output / "metrics_vs_updates.png", dpi=150)
    plt.close(figure)


def plot_coverage(output, train, arms):
    figure, (timeline, samples) = plt.subplots(2, 1, figsize=(10, 5), constrained_layout=True)
    indices = {name: index + 1 for index, name in enumerate(train)}
    for row, arm in enumerate(("B", "C"), 1):
        data = arms[arm]
        boot_index = data["bootstrap"]["input_index"] + 1
        boot_names = set(data["bootstrap"]["keyframes"])
        timeline.hlines(row, 1, len(train), color=".8")
        timeline.scatter([indices[n] for n in boot_names], [row] * len(boot_names), color="#185ea6",
                         label="Bootstrap keyframes" if row == 1 else None)
        added = [indices[n] for n in data["keyframes"] if n not in boot_names]
        timeline.scatter(added, [row] * len(added), color="#ba571d", label="Incremental keyframes" if row == 2 else None)
        timeline.scatter([boot_index], [row], marker="|", s=230, color="black",
                         label="Bootstrap completed" if row == 1 else None)
        counts = data["sampled_total"]
        samples.scatter([indices[n] for n in counts], list(counts.values()), label=arm)
    timeline.set_yticks([1, 2])
    timeline.set_yticklabels(["B (25 px)", "C (7.24 px)"])
    timeline.legend(frameon=False, loc="upper left", ncol=3)
    timeline.set_ylim(.6, 2.65)
    samples.set_ylabel("Training draws at 2,000 updates")
    samples.legend(frameon=False)
    for axis in (timeline, samples):
        axis.set_xlim(0, len(train) + 1)
        axis.set_xlabel("Image index in frozen training sequence (1-based)")
    figure.savefig(output / "bootstrap_keyframes_sampling.png", dpi=150)
    plt.close(figure)


def plot_views(output, checkpoints, roles, reference=None):
    names = list(dict.fromkeys(roles.values()))
    columns = {label: path / "heldout" for label, path in checkpoints.items()}
    if reference is not None:
        columns = {"Reference": reference, **columns}
    figure, axes = plt.subplots(len(names), len(columns), figsize=(2 * len(columns), 2.1 * len(names)),
                               constrained_layout=True, squeeze=False)
    for row, name in enumerate(names):
        for col, (label, directory) in enumerate(columns.items()):
            axis = axes[row, col]
            with Image.open(directory / name) as image:
                axis.imshow(image)
            axis.set_xticks([])
            axis.set_yticks([])
            for spine in axis.spines.values():
                spine.set_visible(False)
            if row == 0:
                axis.set_title(label)
            if col == 0:
                axis.set_ylabel(name, rotation=0, ha="right")
    figure.savefig(output, dpi=125)
    plt.close(figure)


def main():
    root = Path(__file__).resolve().parents[1]
    run, output, scheduler_file = [Path(arg).resolve() for arg in sys.argv[1:]]
    split = root / "runs/part2_Re10k-1_split_v1"
    manifest = read(split / "split.json")
    train, tests, size = manifest["train"], manifest["test"], tuple(manifest["image_size"])
    assert len(train) == 142 and len(tests) == 35 and not set(train) & set(tests)
    prereg = read(run / "preregistration.json")
    with scheduler_file.open() as handle:
        scheduler = list(csv.DictReader(handle))
    successful_job = scheduler[-1]
    assert successful_job["status"] == "DONE"
    a = root / prereg["A"]["run"]
    a_diagnostic = read(a / "reconstruction_diagnostics.json")
    arms = {arm: read(run / arm / "diagnostic.json") for arm in ("B", "C")}
    checkpoints = dict(zip(LABELS, (a, run / "B/native", run / "B/continued", run / "C/native", run / "C/continued")))
    evaluations = {label: read_evaluation(path, tests, size) for label, path in checkpoints.items()}
    poses = {label: metadata(path) for label, path in checkpoints.items()}
    fit = {label: read(path / "pose.json") for label, path in checkpoints.items()}
    for arm, native_label, final_label in (("B", "B30", "B2000"), ("C", "C-native", "C2000")):
        data = arms[arm]
        assert data["input_count"] == 142 and data["total_updates"] == 2000
        assert data["total_step_calls"] - data["empty_scene_early_returns"] == 2000
        assert data["incremental_outcomes"].get("accepted", 0) == len(data["keyframes"]) - len(data["bootstrap"]["keyframes"])
        assert data["snapshot_preserved_rng"] and data["same_optimizer"] and data["fixed_keyframes_and_topology"]
        assert list(poses[native_label]) == list(poses[final_label]) == data["keyframes"]
        assert set(data["keyframes"]) <= set(train)
        assert all(poses[native_label][n][1] == poses[final_label][n][1] for n in data["keyframes"])
        assert sum(data["sampled_native"].values()) == data["native_updates"]
        assert sum(data["sampled_total"].values()) == 2000
        assert isclose(max_pose_delta(poses[native_label], poses[final_label]), max(data["max_abs_w2c_change"].values()), abs_tol=1e-7)
    assert arms["B"]["native_updates"] == 30
    assert isclose(arms["B"]["min_displacement_px"], 25)
    assert isclose(arms["C"]["min_displacement_px"], .02 * sum(d * d for d in size)**.5)
    output.mkdir()
    stage_rows = {}
    for label, path in checkpoints.items():
        data = arms.get(label[0])
        is_final = label.endswith("2000")
        eval_data = evaluations[label]
        stage_rows[label] = {
            "stage": label, "input_count": len(train), "test_count": len(tests),
            "min_displacement_px": data["min_displacement_px"] if data else 25,
            "updates": (data["total_updates" if is_final else "native_updates"] if data else 30),
            "keyframes": len(poses[label]), "nodes": data["exported_nodes"] if data else read(a / "smoke_summary.json")["exported_hierarchy_nodes"],
            "ate_rmse": fit[label]["ate_rmse"], **eval_data["means"],
            "render_and_score_seconds": eval_data["eval_seconds"],
            "eval_peak_allocated_gib": eval_data["peak_allocated_gib"],
            "run": str(path.relative_to(root)),
        }
    deltas = []
    comparisons = []
    for newer, older in CONTRASTS:
        diff_rows = [{metric: new[metric] - old[metric] for metric in METRICS}
                     for new, old in zip(evaluations[newer]["views"], evaluations[older]["views"])]
        deltas.extend({"new": newer, "old": older, "name": name, **diff}
                      for name, diff in zip(tests, diff_rows))
        comparisons.append({
            "new": newer, "old": older,
            "mean_delta": {metric: mean(row[metric] for row in diff_rows) for metric in METRICS},
            "improved_count": {metric: sum((row[metric] if metric in ("psnr", "ssim") else -row[metric]) > 0
                                           for row in diff_rows) for metric in METRICS},
        })
    shared = poses["B30"].keys() & poses["A30"].keys()
    reproduction = {"keyframes_identical": list(poses["B30"]) == list(poses["A30"]),
                    "old_bootstrap": a_diagnostic["bootstrap"][0], "rerun_bootstrap": arms["B"]["bootstrap"],
                    "shared_keyframes": sorted(shared),
                    "max_abs_w2c_change": max_pose_delta(poses["B30"], poses["A30"]) if shared else None,
                    "max_abs_focal_px_change": max((abs(poses["B30"][n][1] - poses["A30"][n][1]) for n in shared),
                                                 default=None)}
    write_csv(output / "stages.csv", list(stage_rows["A30"]), stage_rows.values())
    write_csv(output / "heldout_per_view.csv", ["stage", "name", *METRICS],
              ({"stage": label, **view} for label, data in evaluations.items() for view in data["views"]))
    write_csv(output / "paired_deltas.csv", ["new", "old", "name", *METRICS], deltas)
    resources = []
    for arm, data in arms.items():
        resources.append({"arm": arm, "job_id": successful_job["job_id"], "gpu": data["gpu"],
                          "reconstruction_seconds": data["reconstruction_seconds"],
                          "continuation_seconds": data["continuation_seconds"],
                          "process_seconds": read(run / arm / "training_process.json")["wall_seconds"],
                          "native_peak_allocated_gib": data["native_peak_allocated_gib"],
                          "native_peak_reserved_gib": data["native_peak_reserved_gib"],
                          "peak_allocated_gib": data["peak_allocated_gib"], "peak_reserved_gib": data["peak_reserved_gib"]})
    write_csv(output / "resources.csv", list(resources[0]), resources)
    samples = [{"arm": arm, "keyframe": name, "training_index": train.index(name),
                "sampling_weight": data["native_sampling_weights"][name],
                **{phase: data[f"sampled_{phase}"][name] for phase in ("native", "continuation", "total")}}
               for arm, data in arms.items() for name in data["keyframes"]]
    write_csv(output / "keyframe_draws.csv", list(samples[0]), samples)
    trace = []
    for arm, data in arms.items():
        counts_by_input = data["native_keyframes_and_updates_by_input"]
        counts = {"keyframes": 0, "gaussian_updates": 0}
        for index, name in enumerate(train):
            counts = counts_by_input.get(str(index), counts)
            trace.append({"arm": arm, "input_index": index, "image": name, **counts})
        assert counts["keyframes"] == len(data["keyframes"])
        assert counts["gaussian_updates"] == data["native_updates"]
        (output / f"registration_{arm}.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    write_csv(output / "native_trace.csv", list(trace[0]), trace)
    summary = {"protocol": prereg, "stages": stage_rows, "contrasts": comparisons, "reproduction": reproduction,
               "alignments": {label: {key: pose[key] for key in ("conditioning", "ate_rmse", "scale")}
                              for label, pose in fit.items()},
               "resources": resources, "scheduler": scheduler, "validated_renders": 175}
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    plot_steps(output, stage_rows)
    plot_coverage(output, train, arms)
    plot_views(output / "fixed_view_comparison.jpg", checkpoints, prereg["fixed_views"])
    plot_views(output / "fixed_view_with_reference.jpg", checkpoints, prereg["fixed_views"], split / "test")

    lines = [
        "# Re10k-1 i3dgs 等预算诊断", "",
        "沿用去重后的 142 张训练图和固定 35 张保留图（256×256）。各模型用其注册训练相机拟合正尺度 Sim(3)，"
        "然后独立重载模型并渲染同一批参考保留相机。35 张图只用于预设对照评分。5 个检查点共 175 张渲染通过逐图解码、尺寸、名单及有限指标核验。",
        "", "| 检查点 | 门槛 px | 高斯更新 | 注册帧 | 导出节点 | PSNR dB ↑ | SSIM ↑ | LPIPS ↓ | ATE RMSE |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in stage_rows.values():
        lines.append("| {stage} | {min_displacement_px:.3f} | {updates} | {keyframes} | {nodes} | "
                     "{psnr:.4f} | {ssim:.5f} | {lpips_vgg:.5f} | {ate_rmse:.6f} |".format(**row))
    lines += ["", "| 成对差值 | ΔPSNR dB | ΔSSIM | ΔLPIPS | 改善张数 PSNR / SSIM / LPIPS |",
              "|---|---:|---:|---:|---:|"]
    for pair in comparisons:
        d = pair["mean_delta"]
        counts = " / ".join(str(pair["improved_count"][m]) for m in METRICS[:3])
        lines.append(f"| {pair['new']} − {pair['old']} | {d['psnr']:+.4f} | {d['ssim']:+.5f} | {d['lpips_vgg']:+.5f} | {counts}（各 35 张） |")
    lines += [
        "",
        f"A30 是保留的旧运行。B30 以同配置和种子重跑，共同注册帧 {len(shared)} 张，"
        f"注册顺序{'一致' if reproduction['keyframes_identical'] else '有差异'}。",
        "",
    ]
    if shared:
        lines.insert(-1, f"同名世界到相机矩阵最大元素差 {reproduction['max_abs_w2c_change']:.3g}，"
                         f"焦距最大差 {reproduction['max_abs_focal_px_change']:.3g} px。")
    for arm, data in arms.items():
        event = data["bootstrap"]
        outcomes = data["incremental_outcomes"]
        counts = "，".join(f"{reason} {count} 次" for reason, count in outcomes.items())
        incremental = f"增量记录为 {counts}。" if counts else "无增量注册尝试。"
        lines.append(f"- {arm} 在第 {event['input_index'] + 1}/142 个输入（`{event['image']}`）完成初始化，"
                     f"引导使用 {len(event['keyframes'])} 帧。{incremental}"
                     f"原生末尾累计 {data['native_updates']} 次实际高斯更新，继续 {2000 - data['native_updates']} 次。"
                     f"续训前后最大位姿矩阵元素变化 {max(data['max_abs_w2c_change'].values()):.3g}。")
    lines += ["",
              "B 与 C 在各自原生末尾只导出供渲染的 PLY 和元数据，直接在同一活场景继续。导出前后 Python、NumPy、Torch CPU/CUDA 及场景生成器状态一致。"
              "续训沿用原生稀疏 Adam、曝光与位姿更新规则，关键帧集合、采样权重、焦距和高斯拓扑固定。"
              "因此 B2000−B30 衡量加步数的整套原生优化效果，含位姿可更新帧的变化。C2000−B2000 衡量同总步数下降低门槛的整体效果，"
              "同时包含引导、注册、姿态、几何与采样分布的差异。各组 ATE 来自各自拟合帧，只用于组内诊断。",
              "",
              f"作业 {successful_job['job_id']} 使用单 GPU 与 4 CPU，排队 {successful_job['queue_minutes']} 分钟，调度执行 {successful_job['scheduler_run_seconds']} 秒。",
              ""]
    for row in resources:
        lines.append(f"- {row['arm']}（{row['gpu']}）重建 {row['reconstruction_seconds']:.2f} 秒，续训 {row['continuation_seconds']:.2f} 秒，"
                     f"训练进程共 {row['process_seconds']:.2f} 秒。PyTorch 峰值分配/保留 {row['peak_allocated_gib']:.2f}/{row['peak_reserved_gib']:.2f} GiB。")
    fixed = prereg["fixed_views"]
    worst = fixed["historical_indoor_failure"]
    b, c = (next(row for row in evaluations[label]["views"] if row["name"] == worst) for label in ("B2000", "C2000"))
    lines += ["", "图像对照按预注册选首、中、末帧。旧 A 最低 PSNR 为首帧，历史退化视角为末帧，两者均已覆盖。",
              f"历史退化视角 `{worst}` 在等预算对照中由 B 的 {b['psnr']:.2f} dB 降至 C 的 {c['psnr']:.2f} dB。",
              "", "- [预算与指标](metrics_vs_updates.png)", "- [引导、关键帧与采样覆盖](bootstrap_keyframes_sampling.png)",
              "- [固定视角渲染](fixed_view_comparison.jpg)", "- [逐图指标](heldout_per_view.csv)", ""]
    (output / "report.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
