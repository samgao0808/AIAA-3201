"""Convert official VGGT / VGGT-Ω depth and cameras to a 3DGS input."""
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
import torch

ROOT = Path(__file__).resolve().parents[1]
REVISIONS = {
    "vggt": "a288dd0f14786c93483e45524328726ab7b1b4ce",
    "vggt-omega": "48b23c8ce72c9a8fcf987f0d7f43d8e4870759f6",
}


def source_revision(model_root, method):
    git_dir = model_root / ".git"
    head = (git_dir / "HEAD").read_text().strip()
    if head.startswith("ref: "):
        ref = head.removeprefix("ref: ")
        loose = git_dir / ref
        if loose.is_file():
            head = loose.read_text().strip()
        else:
            entries = (line.split() for line in (git_dir / "packed-refs").read_text().splitlines()
                       if line and not line.startswith(("#", "^")))
            head = next(sha for sha, name in entries if name == ref)
    if head != REVISIONS[method]:
        raise ValueError(f"Unexpected {method} source revision: {head}")
    return head


def predict(method, checkpoint, paths, resolution):
    if method == "da3-base":
        return predict_da3(checkpoint, paths, resolution)
    model_root = ROOT / "src" / method
    version = source_revision(model_root, method)
    sys.path.insert(0, str(model_root))
    if method == "vggt":
        from vggt.models.vggt import VGGT
        from vggt.utils.pose_enc import pose_encoding_to_extri_intri as decode
        model = VGGT()
        patch = 14
    else:
        from vggt_omega.models import VGGTOmega
        from vggt_omega.utils.load_fn import load_and_preprocess_images
        from vggt_omega.utils.pose_enc import encoding_to_camera as decode
        model = VGGTOmega()
        patch = 16
    if resolution % patch:
        raise ValueError(f"Resolution must be divisible by {patch}")

    with Image.open(paths[0]) as image:
        width, height = image.size
    longest = max(width, height)
    size = tuple(max(patch, patch * round(x * resolution / longest / patch)) for x in (width, height))
    for path in paths:
        with Image.open(path) as image:
            if image.size != (width, height):
                raise ValueError("Expected constant input image dimensions")
    if method == "vggt-omega":
        if resolution != 416 or not .5 <= height / width <= 2:
            raise ValueError("Omega reproduction requires 416 and uncropped camera coordinates")
        inputs = load_and_preprocess_images(paths, image_resolution=416, mode="balanced")
        size = (inputs.shape[-1], inputs.shape[-2])
        rgb = inputs.permute(0, 2, 3, 1).mul(255).round().byte().numpy()
        inputs = inputs.cuda()
    else:
        rgb = []
        for path in paths:
            with Image.open(path) as image:
                rgb.append(np.array(image.convert("RGB").resize(size, Image.Resampling.BICUBIC)))
        rgb = np.stack(rgb)
        inputs = torch.from_numpy(rgb).permute(0, 3, 1, 2).float().div_(255).cuda()
    checkpoint_state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    model.load_state_dict(checkpoint_state, strict=True, assign=True)
    del checkpoint_state
    if method == "vggt":
        model.point_head = None
        model.track_head = None
    model = model.eval().cuda()
    torch.cuda.synchronize()
    loaded = perf_counter()
    with torch.inference_mode():
        if method == "vggt":
            amp = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            with torch.autocast("cuda", dtype=amp):
                result = model(inputs)
        else:
            result = model(inputs)
        extrinsics, intrinsics = decode(result["pose_enc"].float(), size[::-1])
    torch.cuda.synchronize()
    forward_seconds = perf_counter() - loaded
    depth = result["depth"][0].float().cpu().numpy().reshape(len(paths), size[1], size[0])
    confidence = result["depth_conf"][0].float().cpu().numpy().reshape(depth.shape)
    e, k = extrinsics[0].float().cpu().numpy(), intrinsics[0].float().cpu().numpy()
    return e, k, depth, confidence, rgb, (width, height), version, forward_seconds


def predict_da3(checkpoint, paths, resolution):
    from depth_anything_3.api import DepthAnything3

    with Image.open(paths[0]) as image:
        size = image.size
    model = DepthAnything3.from_pretrained(str(checkpoint), local_files_only=True).eval().cuda()
    upstream_forward = model.forward
    forward_seconds = 0.0

    def timed_forward(*args, **kwargs):
        nonlocal forward_seconds
        torch.cuda.synchronize()
        start = perf_counter()
        output = upstream_forward(*args, **kwargs)
        torch.cuda.synchronize()
        forward_seconds = perf_counter() - start
        return output

    model.forward = timed_forward
    with torch.inference_mode():
        p = model.inference([str(path) for path in paths], process_res=resolution,
                            process_res_method="upper_bound_resize", ref_view_strategy="saddle_balanced")
    revision = json.loads((ROOT / "src/source_manifest.json").read_text())["Depth-Anything-3"]["commit"]
    return p.extrinsics[:, :3, :], p.intrinsics, p.depth, p.conf, p.processed_images, size, revision, forward_seconds


def export_model(run, names, ext, k, depth, confidence, rgb, original_size, budget):
    h, w = depth.shape[-2:]
    width, height = original_size
    sparse = run / "sparse" / "0"
    sparse.mkdir(parents=True)
    rng = np.random.default_rng(0)
    point_budget = max(1, budget // len(names))
    clouds, colors = [], []
    if not np.isfinite(ext).all() or not np.isfinite(k).all() or np.any(k[:, [0, 1], [0, 1]] <= 0):
        raise ValueError("Invalid model cameras")
    if not np.allclose(k[:, 0, 2], w / 2, atol=1e-3) or not np.allclose(k[:, 1, 2], h / 2, atol=1e-3):
        raise ValueError("Graphdeco training expects centered principal points")

    with (sparse / "cameras.txt").open("w") as cameras, (sparse / "images.txt").open("w") as images:
        for i, name in enumerate(names):
            fx, fy, cx, cy = k[i, 0, 0], k[i, 1, 1], k[i, 0, 2], k[i, 1, 2]
            cameras.write(f"{i+1} PINHOLE {width} {height} {fx*width/w} {fy*height/h} {cx*width/w} {cy*height/h}\n")
            r, t = ext[i, :, :3], ext[i, :, 3]
            quat = Rotation.from_matrix(r).as_quat()[[3, 0, 1, 2]]
            values = " ".join(str(float(x)) for x in [*quat, *t])
            images.write(f"{i+1} {values} {i+1} {name}\n\n")

            good = np.flatnonzero((np.isfinite(depth[i]) & (depth[i] > 0) & np.isfinite(confidence[i])).ravel())
            if good.size == 0:
                raise ValueError(f"No valid depth for {name}")
            conf = confidence[i].ravel()[good]
            good = good[conf >= np.quantile(conf, 0.5)]
            sample = rng.choice(good, min(point_budget, len(good)), replace=False)
            y, x = np.unravel_index(sample, (h, w))
            d = depth[i, y, x]
            camera_points = np.stack(((x + 0.5 - cx) * d / fx, (y + 0.5 - cy) * d / fy, d), axis=-1)
            clouds.append((camera_points - t) @ r)
            colors.append(rgb[i, y, x])

    pts, col = np.concatenate(clouds), np.concatenate(colors)
    with (sparse / "points3D.txt").open("w") as points:
        for i, (xyz, color) in enumerate(zip(pts, col), 1):
            values = " ".join(str(x) for x in [*xyz, *color])
            points.write(f"{i} {values} 0\n")
    return len(pts)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("method", choices=("vggt", "vggt-omega", "da3-base"))
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("images", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("--resolution", type=int, required=True)
    parser.add_argument("--points", type=int, default=100_000)
    args = parser.parse_args()
    args.run.mkdir()
    names = sorted(p.name for p in args.images.iterdir() if p.is_file())
    if len(names) < 3 or args.points < len(names):
        raise ValueError("Invalid input or point budget")
    paths = [args.images / name for name in names]
    torch.manual_seed(0)
    torch.cuda.reset_peak_memory_stats()
    started = perf_counter()
    ext, k, depth, conf, rgb, size, revision, forward = predict(
        args.method, args.checkpoint.resolve(), paths, args.resolution)
    count = export_model(args.run, names, ext, k, depth, conf, rgb, size, args.points)
    (args.run / "images").symlink_to(args.images.resolve(), target_is_directory=True)
    summary = {
        "method": args.method, "seed": 0, "input_count": len(names), "registered": names,
        "init_seconds": perf_counter() - started, "forward_seconds": forward,
        "input_size": list(size), "inference_size": [rgb.shape[2], rgb.shape[1]],
        "preprocessing": {
            "da3-base": "DA3 upper_bound_resize, saddle_balanced, camera decoder, no pose inputs",
            "vggt-omega": "Official Omega load_and_preprocess_images, balanced mode, image_resolution=416",
            "vggt": "Aspect-preserving bicubic with rounding to model patch multiple, no crop/pad",
        }[args.method],
        "point_count": count, "point_policy": "Uniform per view over upper half of finite depth confidence",
        "checkpoint": str(args.checkpoint.resolve()), "code_revision": revision,
        "peak_allocated_GiB": torch.cuda.max_memory_allocated() / 2**30,
        "peak_reserved_GiB": torch.cuda.max_memory_reserved() / 2**30,
        "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
    }
    (args.run / "init.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print({k: v for k, v in summary.items() if k != "registered"}, flush=True)


if __name__ == "__main__":
    main()
