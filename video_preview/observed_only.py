"""Encode the observed Waymo clip while the rendering job waits for a GPU."""

from pathlib import Path

from render_review_clips import PROJECT, encode, observed_frames, track_for

split = PROJECT / "runs/part2_Waymo-405841_split_v1"
track = track_for("Waymo-405841", split)
size = (384, 256)
output = Path("observed_preview")
output.mkdir()
file = output / "05_Waymo-405841_Observed.mp4"
frames = encode(file, observed_frames(split, track, size), size, pause_frames=24)
print("VERIFIED", file, frames, "frames", flush=True)
