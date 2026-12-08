"""Measure camera accuracy of COLMAP initialization before 3DGS."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pycolmap
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "baseline" / "teammate"))
from eval_geometry import align_sim3, reference_c2w


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("initialization", type=Path)
    parser.add_argument("split", type=Path)
    args = parser.parse_args()
    model = pycolmap.Reconstruction(str(args.initialization / "sparse" / "0"))
    ref = {r["image_name"]: reference_c2w(r) for r in json.loads((args.split / "cameras.json").read_text())}
    estimated = {im.name: im.cam_from_world().inverse().matrix()
                 for im in model.images.values() if im.has_pose}
    names = sorted(estimated)
    split = json.loads((args.split / "split.json").read_text())
    if not set(names) <= set(split["train"]) or len(names) < 3:
        raise ValueError("Unexpected camera coverage")
    model_poses = np.array([estimated[n] for n in names])
    reference_poses = np.array([ref[n] for n in names])
    model_centers = model_poses[:, :3, 3]
    reference_centers = reference_poses[:, :3, 3]
    scale, rot, translation, singular = align_sim3(model_centers, reference_centers)
    residual = np.linalg.norm(scale * model_centers @ rot.T + translation - reference_centers, axis=1)
    orientation_error = Rotation.from_matrix(
        reference_poses[:, :3, :3].transpose(0, 2, 1) @ rot @ model_poses[:, :3, :3]
    ).magnitude()
    stats = {
        "scene": split["scene"], "num_input": len(split["train"]), "num_registered": len(names),
        "alignment": "Positive-scale Sim(3) on registered training camera centers",
        "ate_rmse_reference_units": float(np.sqrt(np.mean(residual**2))),
        "rotation_median_deg": float(np.median(np.degrees(orientation_error))),
        "sim3_scale": float(scale), "covariance_singular_values": singular.tolist(),
        "views": [{"name": n, "center_error": float(e), "rotation_error_deg": float(a)}
                  for n, e, a in zip(names, residual, np.degrees(orientation_error))],
    }
    (args.initialization / "camera_accuracy.json").write_text(json.dumps(stats, indent=2) + "\n")
    print({k: v for k, v in stats.items() if k != "views"})


if __name__ == "__main__":
    main()
