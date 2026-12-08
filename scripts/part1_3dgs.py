"""Instrument the local Graphdeco copy, then score fixed reference views."""
import argparse
import csv
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path
import sys
from time import perf_counter

import lpips
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src/gaussian-splatting"), str(ROOT / "baseline/teammate")]
from eval_geometry import align_sim3, reference_c2w, reference_to_model_w2c
from gaussian_renderer import render
from scene import GaussianModel
from scene.cameras import MiniCam
from utils.graphics_utils import focal2fov, getProjectionMatrix
from fused_ssim import fused_ssim


def write_json(path, values):
    path.write_text(json.dumps(values, indent=2, allow_nan=False) + "\n")


def memory():
    return {
        "peak_allocated_GiB": torch.cuda.max_memory_allocated() / 2**30,
        "peak_reserved_GiB": torch.cuda.max_memory_reserved() / 2**30,
    }


def train(args):
    script = ROOT / "src/gaussian-splatting/train.py"
    model = args.run / "model"
    sys.argv = [
        str(script), "-s", str(args.initialization), "-m", str(model), "--iterations",
        str(args.steps), "--position_lr_max_steps", str(args.steps), "--resolution", "1",
        "--disable_viewer", "--test_iterations", "-1", "--densify_until_iter",
        str(args.steps * 3 // 4), "--data_device", "cpu",
    ]
    write_json(args.run / "train_command.json", sys.argv)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = perf_counter()

    with (args.run / "convergence.csv").open("w", newline="", buffering=1) as file:
        writer = csv.writer(file)
        writer.writerow(["step", "wall_seconds", "training_loss", "l1", "gpu_step_ms"])

        def log_step(_tb, step, l1, loss, _loss_fn, elapsed, *_):
            if step == 1 or step % 10 == 0 or step == args.steps:
                writer.writerow([step, perf_counter() - started, loss.item(), l1.item(), elapsed])

        def install_logger():
            # The upstream function is defined before the main entry point.
            sys._getframe(1).f_globals["training_report"] = log_step

        source = script.read_text()
        marker = '    training(lp.extract(args),'
        if source.count(marker) != 1:
            raise RuntimeError("Unexpected Graphdeco training entry point")
        source = source.replace(marker, "    install_logger()\n" + marker)
        exec(compile(source, str(script), "exec"), {
            "__name__": "__main__", "__file__": str(script), "install_logger": install_logger,
        })
    torch.cuda.synchronize()
    write_json(args.run / "train_runtime.json", {
        **memory(), "train_seconds": perf_counter() - started,
        "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
        "cuda_build": torch.version.cuda,
        "memory_scope": "PyTorch allocator during 3DGS training; excludes CUDA context and driver",
    })


def score(args):
    from types import SimpleNamespace

    reference = {r["image_name"]: r for r in json.loads((args.split / "cameras.json").read_text())}
    split = json.loads((args.split / "split.json").read_text())
    model = args.run / "model"
    estimated = {c["img_name"]: c for c in json.loads((model / "cameras.json").read_text())}
    names = sorted(estimated)
    if len(names) < 3 or not set(names) <= set(split["train"]) or set(names) & set(split["test"]):
        raise ValueError("Insufficient or unexpected training cameras")
    centers = np.array([estimated[n]["position"] for n in names])
    targets = np.array([reference_c2w(reference[n]) for n in names])
    scale, rot, translation, singular = align_sim3(centers, targets[:, :3, 3])
    aligned = scale * centers @ rot.T + translation
    errors = np.linalg.norm(aligned - targets[:, :3, 3], axis=1)
    estimated_r = np.array([estimated[n]["rotation"] for n in names])
    angle = Rotation.from_matrix(targets[:, :3, :3].transpose(0, 2, 1) @ rot @ estimated_r).magnitude()
    write_json(args.run / "pose.json", {
        "reference": "Course c2w poses, OpenCV axes, original reference units",
        "alignment": "Positive-scale Umeyama Sim(3) on registered train camera centers",
        "num_input": len(split["train"]), "num_registered": len(names),
        "missing_train": sorted(set(split["train"]) - set(names)),
        "scale": scale, "rotation": rot.tolist(), "translation": translation.tolist(),
        "covariance_singular_values": singular.tolist(),
        "ate_rmse": float(np.sqrt(np.mean(errors**2))),
        "rotation_median_deg": float(np.median(np.degrees(angle))),
        "views": [{"name": n, "center_error": float(e), "rotation_error_deg": math.degrees(a)}
                  for n, e, a in zip(names, errors, angle)],
    })
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    started = perf_counter()
    gs = GaussianModel(3)
    gs.load_ply(str(model / "point_cloud" / f"iteration_{args.steps}" / "point_cloud.ply"))
    perceptual = lpips.LPIPS(net="vgg", pnet_rand=True)
    weights = torch.load(BytesIO(args.trunk.read_bytes()), map_location="cpu", weights_only=True)
    perceptual.net.load_state_dict(weights, strict=True)
    perceptual = perceptual.cuda().eval()
    pipe = SimpleNamespace(debug=False, antialiasing=False, compute_cov3D_python=False, convert_SHs_python=False)
    background = torch.zeros(3, device="cuda")
    output = args.run / "heldout"
    output.mkdir()
    rows = []
    with torch.inference_mode():
        for name in split["test"]:
            record = reference[name]
            with Image.open(args.split / "test" / name) as image:
                rgb = np.array(image.convert("RGB"))
            h, w = rgb.shape[:2]
            fovx, fovy = focal2fov(record["fx"] * w, w), focal2fov(record["fy"] * h, h)
            near, far = 0.01, 100.0
            view = reference_to_model_w2c(reference_c2w(record), scale, rot, translation)
            view = torch.tensor(view.T.copy(), device="cuda", dtype=torch.float32)
            proj = getProjectionMatrix(near, far, fovx, fovy)
            # Course intrinsics use image-edge coordinates. The rasterizer maps
            # NDC zero to the center between the middle two pixels.
            proj[0, 2] = 2 * record["cx"] - 1
            proj[1, 2] = 2 * record["cy"] - 1
            camera = MiniCam(w, h, fovy, fovx, near, far, view, view @ proj.T.cuda())
            pred = render(camera, gs, pipe, background)["render"]
            truth = torch.tensor(rgb, device="cuda").permute(2, 0, 1).float() / 255
            mse = (pred - truth).square().mean().item()
            row = {
                "name": name, "psnr": -10 * math.log10(max(mse, 1e-12)),
                "ssim": fused_ssim(pred[None], truth[None], train=False).item(),
                "lpips_vgg": perceptual(pred[None] * 2 - 1, truth[None] * 2 - 1).item(),
                "black_pixel_fraction": (pred.amax(dim=0) < 0.01).float().mean().item(),
            }
            Image.fromarray((pred.permute(1, 2, 0).cpu().numpy() * 255).round().astype("uint8")).save(output / name)
            rows.append(row)
            print(row, flush=True)
    write_json(args.run / "heldout.json", {
        **memory(), "eval_seconds": perf_counter() - started, "test_count": len(rows),
        "means": {k: float(np.mean([row[k] for row in rows])) for k in rows[0] if k != "name"},
        "views": rows,
    })


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("initialization", type=Path)
    parser.add_argument("split", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("trunk", type=Path)
    parser.add_argument("--steps", type=int, default=2000)
    args = parser.parse_args()
    for name in ("initialization", "split", "run", "trunk"):
        setattr(args, name, getattr(args, name).resolve())
    init = json.loads((args.initialization / "init.json").read_text())
    split = json.loads((args.split / "split.json").read_text())
    training = {path.name for path in (args.initialization / "images").iterdir() if path.is_file()}
    if training != set(split["train"]) or training & set(split["test"]):
        raise ValueError("Training images do not match the frozen split")
    args.run.mkdir()
    started = perf_counter()
    train(args)
    score(args)
    write_json(args.run / "total.json", {
        "initialization": str(args.initialization), "split": str(args.split),
        "split_sha256": hashlib.sha256((args.split / "split.json").read_bytes()).hexdigest(),
        "graphdeco_revision": "54c035f7834b564019656c3e3fcc3646292f727d",
        "iterations": args.steps, "seed": 0, "initialization_seconds": init["init_seconds"],
        "train_plus_score_seconds": perf_counter() - started,
        "total_compute_seconds_excluding_queue_and_setup": init["init_seconds"] + perf_counter() - started,
    })


if __name__ == "__main__":
    main()
