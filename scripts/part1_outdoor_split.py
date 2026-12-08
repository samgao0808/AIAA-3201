"""Prepare content-disjoint outdoor splits from the course archive."""
import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
import re
import zipfile

import cv2
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation


def waymo_frame(archive, member):
    stem = Path(member).stem
    base = "405841/FRONT"
    text = archive.read(f"{base}/calib/{stem}.txt").decode()
    values = {k: float(v) for k, v in re.findall(r"(\w+):\s*(\S+)", text)}
    c2w = np.loadtxt(BytesIO(archive.read(f"{base}/gt/{stem}.txt")))
    if not np.allclose(c2w[3], [0, 0, 0, 1]) or not np.isclose(np.linalg.det(c2w[:3, :3]), 1):
        raise ValueError(f"Invalid Waymo camera pose {stem}")
    k = np.array([[values["fx"], 0, values["cx"]], [0, values["fy"], values["cy"]], [0, 0, 1.]])
    distortion = np.array([values[key] for key in ("k1", "k2", "p1", "p2", "k3")])
    return c2w, k, distortion


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("scene", choices=("Waymo-405841", "Dl3dv-2"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--count", type=int, default=64)
    parser.add_argument("--part2", action="store_true")
    args = parser.parse_args()
    waymo = args.scene == "Waymo-405841"
    folder = "405841/FRONT/rgb" if waymo else "DL3DV-2/rgb"
    args.output.mkdir()
    for name in ("train", "test", "staging"):
        (args.output / name).mkdir()
    records, hashes = {}, {}
    with zipfile.ZipFile(args.archive) as archive:
        members = sorted(n for n in archive.namelist() if Path(n).parent.as_posix() == folder and n.endswith(".png"))
        if not waymo:
            records = {r["image_name"]: r for r in json.loads(archive.read("DL3DV-2/cameras.json"))}
        for member in members:
            name = Path(member).name
            with Image.open(BytesIO(archive.read(member))) as image:
                rgb = np.array(image.convert("RGB"))
            if waymo:
                c2w, k, distortion = waymo_frame(archive, member)
                # Preserve nominal focal lengths, and discard the distorted edges by
                # center-cropping to a fixed 3:2 crop before downsampling.
                h, w = rgb.shape[:2]
                if (w, h) != (1920, 1280):
                    raise ValueError(f"Unexpected Waymo dimensions {(w, h)}")
                rgb = cv2.undistort(rgb, k, distortion)[160:1120, 240:1680]
                rgb = cv2.resize(rgb, (384, 256), interpolation=cv2.INTER_AREA)
                records[name] = {"image_name": name, "cam_quat": Rotation.from_matrix(c2w[:3, :3]).as_quat().tolist(),
                                 "cam_trans": c2w[:3, 3].tolist(), "fx": k[0, 0] / 1440,
                                 "fy": k[1, 1] / 960, "cx": (k[0, 2] - 240 + .5) / 1440,
                                 "cy": (k[1, 2] - 160 + .5) / 960}
            if name not in records:
                raise ValueError(f"No reference pose for {name}")
            hashes[name] = hashlib.sha256(rgb.tobytes()).hexdigest()
            Image.fromarray(rgb).save(args.output / "staging" / name)
    names = list(hashes)
    test = names[::8]
    seen = {hashes[n] for n in test}
    eligible = []
    for name in names:
        if hashes[name] not in seen:
            eligible.append(name)
            seen.add(hashes[name])
    stride = 10 if waymo else 30
    sparse = []
    if args.part2:
        seen = {hashes[n] for n in test}
        for name in names[1::stride]:
            if hashes[name] not in seen:
                sparse.append(name)
                seen.add(hashes[name])
        remaining = []
        for name in names:
            if hashes[name] not in seen:
                remaining.append(name)
                seen.add(hashes[name])
        eligible = sorted(sparse + remaining)
    count = len(eligible) if args.part2 else min(len(eligible), args.count)
    if count < 3:
        raise ValueError("Insufficient content-disjoint frames")
    train = [eligible[(len(eligible) - 1) * i // (count - 1)] for i in range(count)]
    for split, selection in (("train", train), ("test", test)):
        for name in selection:
            (args.output / "staging" / name).rename(args.output / split / name)
    if args.part2:
        for mode, subset in (("full", train), ("sparse", sparse)):
            images = args.output / mode / "images"
            images.mkdir(parents=True)
            for name in subset:
                (images / name).symlink_to(Path("../../train") / name)
    for path in (args.output / "staging").iterdir():
        path.unlink()
    (args.output / "staging").rmdir()
    (args.output / "cameras.json").write_text(json.dumps([records[n] for n in names], indent=2) + "\n")
    (args.output / "split.json").write_text(json.dumps({
        "scene": args.scene, "source": str(args.archive.resolve()),
        "image_size": [384, 256] if waymo else [256, 256],
        "train": train, "test": test, "rgb_sha256": hashes,
        **({"sparse": sparse, "sparse_stride": stride, "original_order": names,
            "sparse_offset_zero_based": 1} if args.part2 else {}),
        "eligible_train_count": len(eligible),
        "selection": ("Hold out every eighth original frame, then select sparse indices 1::stride from the original "
                      "sequence, removing held-out RGB and repeats. Full retains all eligible unique RGB, prioritizing "
                      "sparse representatives." if args.part2 else
                      "Every eighth sorted frame is held out; even index spacing among remaining unique RGB"),
        "preprocessing": "All methods use the same course-calibration rectified RGB; 1440x960 centered crop then 384x256"
        if waymo else "Course RGB at native 256x256; no rectification",
    }, indent=2) + "\n")
    print(f"{args.scene}: train {len(train)}/{len(eligible)}, test {len(test)}", flush=True)


if __name__ == "__main__":
    main()
