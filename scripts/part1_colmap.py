"""Run CPU COLMAP on a frozen image-only directory."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import pycolmap as colmap


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("images", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    args.run.mkdir()
    model = args.run / "candidates"
    model.mkdir()
    database = str(args.run / "database.db")
    images = str(args.images.resolve())
    started = perf_counter()
    colmap.extract_features(
        database, images, camera_model="PINHOLE", camera_mode=colmap.CameraMode.SINGLE,
        extraction_options=colmap.FeatureExtractionOptions(num_threads=args.threads),
        device=colmap.Device.cpu,
    )
    colmap.match_exhaustive(
        database, matching_options=colmap.FeatureMatchingOptions(num_threads=args.threads),
        device=colmap.Device.cpu,
    )
    results = colmap.incremental_mapping(
        database, images, str(model),
        options=colmap.IncrementalPipelineOptions(num_threads=args.threads, random_seed=0),
    )
    if not results:
        raise RuntimeError("COLMAP found no reconstruction")
    best = max(results.values(), key=lambda r: (r.num_reg_images(), r.num_points3D()))
    output = args.run / "sparse" / "0"
    output.mkdir(parents=True)
    best.write(str(output))
    (args.run / "images").symlink_to(args.images.resolve(), target_is_directory=True)
    names = sorted(im.name for im in best.images.values() if im.has_pose)
    inputs = {path.name for path in args.images.iterdir() if path.is_file()}
    if not set(names) <= inputs:
        raise RuntimeError("Unexpected COLMAP image names; stage regular files instead of symlinks")
    summary = {
        "method": "COLMAP", "pycolmap": colmap.__version__,
        "seed": 0, "threads": args.threads,
        "camera_model": "PINHOLE shared", "matching": "CPU exhaustive",
        "init_seconds": perf_counter() - started, "registered": names,
        "input_count": len(inputs),
        "point_count": best.num_points3D(),
        "mean_reprojection_error_px": best.compute_mean_reprojection_error(),
    }
    (args.run / "init.json").write_text(json.dumps(summary, indent=2) + "\n")
    print({k: v for k, v in summary.items() if k != "registered"}, flush=True)


if __name__ == "__main__":
    main()
