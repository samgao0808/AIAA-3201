"""Encode synchronized previews directly from existing scored photographs and renders."""

from pathlib import Path
import json

from render_review_clips import CLIPS, GEOMETRY, PROJECT, encode, number, observed_frames

out = Path("scored_view_previews")
out.mkdir()
for label, scene, branch in CLIPS:
    split = PROJECT / "runs" / ("part2_" + scene + "_split_v1")
    partition = json.loads((split / "split.json").read_text())
    size = tuple(partition["image_size"])
    names = sorted(partition["test"], key=lambda name: number({"image_name": name}))
    cameras = [{"image_name": name} for name in names]
    indices = [number(camera) for camera in cameras]
    repeats = [b - a for a, b in zip(indices[:-1], indices[1:])] + [24 if scene == "Waymo-405841" else 8]
    if branch is None:
        source = observed_frames(split, cameras, size)
    else:
        from PIL import Image
        import numpy as np

        folder = GEOMETRY / "runs/final_v1" / scene / branch / "heldout"
        def load_frames():
            for name in names:
                with Image.open(folder / name) as image:
                    yield np.asarray(image.convert("RGB"), dtype=np.uint8)
        source = load_frames()
    frames = (image for image, count in zip(source, repeats) for _ in range(count))
    path = out / (label + ".mp4")
    count = encode(path, frames, size, pause_frames=0)
    print("VERIFIED", path, count, "encoded frames from", len(names), "scored views.", flush=True)
