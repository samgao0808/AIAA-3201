"""Prepare a frozen, content-disjoint Truck extension of the Part 3 protocol."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from read_write_model import read_cameras_binary, read_images_binary


SPARSE = [f"{i:06d}.jpg" for i in (2, 32, 63, 95, 126, 157, 189, 220, 251)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    poses = read_images_binary(args.source / "sparse/0/images.bin")
    cameras = read_cameras_binary(args.source / "sparse/0/cameras.bin")
    names = sorted(file.name for file in (args.source / "images").glob("*.jpg"))
    assert len(names) == 251 and len(cameras) == 1
    rows = {pose.name: pose for pose in poses.values()}
    assert set(names) == set(rows)
    camera = next(iter(cameras.values()))
    assert camera.model == "PINHOLE"
    fx, fy, cx, cy = map(float, camera.params)
    test = names[::8]
    assert set(SPARSE) <= set(names) - set(test)
    # Use 384px to match the existing wide scene's A30 workload.
    # The official archive stores half-resolution JPEGs and the original-size
    # COLMAP calibration. Normalize K against the COLMAP size once.
    with Image.open(args.source / "images" / names[0]) as image:
        raw_size = image.size
    assert raw_size == ((camera.width + 1) // 2, (camera.height + 1) // 2)
    width = 384
    height = round((raw_size[1] * width / raw_size[0]) / 8) * 8
    assert height > 0
    assert abs(width / height - raw_size[0] / raw_size[1]) < .05
    args.output.mkdir()
    sparse_out = args.output / "sparse/images"
    test_out = args.output / "test"
    sparse_out.mkdir(parents=True)
    test_out.mkdir()
    refs, hashes = [], {}
    for name in sorted(test + SPARSE):
        pose = rows[name]
        assert pose.camera_id == camera.id
        with Image.open(args.source / "images" / name) as raw:
            assert raw.size == raw_size
            rgb = raw.convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
            stem = str(Path(name).with_suffix(".png"))
            rgb.save((test_out if name in test else sparse_out) / stem)
        hashes[stem] = hashlib.sha256(rgb.tobytes()).hexdigest()
        r = pose.qvec2rotmat().T
        assert np.isclose(np.linalg.det(r), 1.)
        refs.append({"image_name": stem, "cam_quat": Rotation.from_matrix(r).as_quat().tolist(),
                     "cam_trans": (-r @ pose.tvec).tolist(),
                     "fx": fx / camera.width, "fy": fy / camera.height,
                     "cx": (cx + .5) / camera.width, "cy": (cy + .5) / camera.height})
    assert len(set(hashes.values())) == len(test) + len(SPARSE), "RGB duplicates across selected views"
    as_png = lambda seq: [str(Path(n).with_suffix(".png")) for n in seq]
    manifest = {"scene": "TnT-truck", "image_size": [width, height], "test": as_png(test),
                "sparse": as_png(SPARSE), "archive_member_count": len(names) + 2,
                "rgb_sha256": hashes, "source_camera_model": camera.model,
                "source_dimensions": list(raw_size),
                "calibration_dimensions": [camera.width, camera.height],
                "selection": "Lexicographic order; every eighth image from zero held out. Nine fixed original names."}
    for filename, payload in (("split.json", manifest), ("cameras.json", refs)):
        (args.output / filename).write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Truck {len(SPARSE)} sparse, {len(test)} held out, {width}x{height}")


if __name__ == "__main__":
    main()
