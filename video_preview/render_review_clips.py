"""Export six unlabelled review clips from the frozen course checkpoints."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image

# Configurable HPC home root (AIAA3201_HPC_ROOT); defaults to the original cluster path.
_HPC_ROOT = os.environ.get('AIAA3201_HPC_ROOT', '/hpc/home/aiaa3201_001')
HOME = Path(_HPC_ROOT + "")
PROJECT = HOME / "xingjian/project4"
GEOMETRY = HOME / "aiaa3201_phase3_geometry_20261117"
ENCODER = next(
    (HOME / "aiaa3201_phase2/envs/i3dgs/lib/python3.12/site-packages/imageio_ffmpeg/binaries").glob("ffmpeg-linux-*")
)
FPS = 24
CLIPS = (
    ("01_Re10k-1_Seeded", "Re10k-1", "seeded2"),
    ("02_Re10k-1_Generated", "Re10k-1", "generated2"),
    ("03_Dl3dv-2_Depth", "Dl3dv-2", "depth2"),
    ("04_Dl3dv-2_Seeded", "Dl3dv-2", "seeded2"),
    ("05_Waymo-405841_Observed", "Waymo-405841", None),
    ("06_Waymo-405841_Generated", "Waymo-405841", "generated2"),
)


def number(camera):
    return int(Path(camera["image_name"]).stem.rsplit("_", 1)[-1])


def track_for(scene, split):
    cameras = json.loads((split / "cameras.json").read_text())
    cameras = sorted(cameras, key=number)
    if scene == "Waymo-405841":
        cameras = [camera for camera in cameras if number(camera) <= 192]
        if cameras[-1]["image_name"] != "000192.png":
            raise ValueError("The fixed failure viewpoint is missing.")
    indices = [number(camera) for camera in cameras]
    if len(indices) < 2 or indices != list(range(indices[0], indices[-1] + 1)):
        raise ValueError("The selected camera track has duplicate or missing frame numbers.")
    return cameras


def observed_frames(split, cameras, size):
    for camera in cameras:
        name = camera["image_name"]
        image_file = split / "test" / name
        if not image_file.is_file():
            image_file = split / "full/images" / name
        with Image.open(image_file) as image:
            if image.size != size:
                raise ValueError(f"{image_file}: expected {size}, found {image.size}")
            yield np.asarray(image.convert("RGB"), dtype=np.uint8)


def generated_frames(split, cameras, size, scene_name, branch, audit):
    import torch
    from eval_audited import get_args, reference_c2w, reference_to_model_w2c, render_exact, SceneModel

    width, height = size
    checkpoint = GEOMETRY / "runs/final_v1" / scene_name / branch
    alignment = json.loads((checkpoint / "pose.json").read_text())
    scale = float(alignment["scale"])
    rotation = np.asarray(alignment["rotation"])
    translation = np.asarray(alignment["translation"])
    sys.argv = ["render_preview", "-s", str(split / "sparse"), "--viewer_mode", "none"]
    args = get_args()
    scene = SceneModel.from_scene(str(checkpoint), args)
    reference = {camera["image_name"]: camera for camera in cameras}
    with torch.inference_mode():
        def render(camera):
            matrix = reference_to_model_w2c(reference_c2w(camera), scale, rotation, translation)
            view = torch.tensor(matrix.T.copy(), device="cuda", dtype=torch.float32)
            img = render_exact(scene, args, view, width, height,
                               camera["fx"] * width, camera["fy"] * height,
                               camera["cx"], camera["cy"])
            return (img.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).round().astype("uint8")

        heldout = json.loads((split / "split.json").read_text())["test"]
        for name in (heldout[0], heldout[len(heldout)//2], heldout[-1]):
            if name not in reference:
                raise ValueError(f"An audit viewpoint is outside the selected camera track: {name}")
            result = render(reference[name])
            with Image.open(checkpoint / "heldout" / name) as original:
                expected = np.asarray(original.convert("RGB"))
            average = float(np.abs(result.astype(np.int16) - expected.astype(np.int16)).mean())
            if average > 0.5:
                raise ValueError(f"Saved evaluation frame {name} differs by {average:.3f} intensity levels.")
            audit.append({"view": name, "mean_absolute_rgb_byte_difference": average})
        for camera in cameras:
            yield render(camera)
    del scene
    torch.cuda.empty_cache()


def encode(path, frames, size, pause_frames):
    width, height = size
    tmp = path.with_suffix(".partial.mp4")
    cmd = [str(ENCODER), "-nostdin", "-hide_banner", "-loglevel", "error", "-n",
           "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", f"{width}x{height}",
           "-framerate", str(FPS), "-i", "pipe:0", "-an",
           "-vf", "scale=3*iw:3*ih:flags=lanczos",
           "-c:v", "libx264", "-threads", "2", "-preset", "fast", "-crf", "15",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(tmp)]
    count = 0
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as process:
        try:
            for pixels in frames:
                if pixels.shape != (height, width, 3):
                    raise ValueError(f"Unexpected frame shape: {pixels.shape}")
                payload = pixels.tobytes()
                process.stdin.write(payload)
                count += 1
            if count == 0:
                raise ValueError("Cannot encode an empty clip.")
            for _ in range(pause_frames):
                process.stdin.write(payload)
            count += pause_frames
        finally:
            process.stdin.close()
        if process.wait() != 0:
            raise RuntimeError(f"FFmpeg failed to encode {path.name}.")
    decoded = subprocess.run(
        [str(ENCODER), "-nostdin", "-v", "error", "-i", str(tmp), "-map", "0:v:0",
         "-progress", "pipe:1", "-nostats", "-f", "null", "-"],
        capture_output=True, text=True, check=True,
    )
    if decoded.stderr.strip():
        raise RuntimeError(decoded.stderr)
    decoded_counts = [int(line.split("=")[1]) for line in decoded.stdout.splitlines() if line.startswith("frame=")]
    if not decoded_counts or decoded_counts[-1] != count:
        raise ValueError(f"{path.name}: expected {count} decoded frames, got {decoded_counts[-1:]}")
    tmp.rename(path)
    return count


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir()
    result = []
    for label, scene, branch in CLIPS:
        split = PROJECT / "runs" / ("part2_" + scene + "_split_v1")
        size = tuple(json.loads((split / "split.json").read_text())["image_size"])
        cameras = track_for(scene, split)
        pause = FPS if scene == "Waymo-405841" else 0
        audit = []
        if branch is None:
            frames = observed_frames(split, cameras, size)
        else:
            frames = generated_frames(split, cameras, size, scene, branch, audit)
        filename = label + ".mp4"
        print("START", filename, flush=True)
        count = encode(output / filename, frames, size, pause)
        print("VERIFIED", filename, count, "frames", flush=True)
        result.append({"file": filename, "scene": scene, "branch": branch, "frames": count,
                       "fps": FPS, "size": [3*size[0], 3*size[1]],
                       "camera_order": [camera["image_name"] for camera in cameras],
                       "hold_frames": pause, "matching_evaluation_views": audit})
    for left, right in zip(result[::2], result[1::2]):
        for key in ("camera_order", "fps", "frames", "size", "hold_frames"):
            if left[key] != right[key]:
                raise ValueError(f"Synchronized clip pair differs in {key}.")
    (output / "validation.json").write_text(json.dumps(result, indent=2) + "\n")
    print("VERIFIED all six clips and synchronized pairs", flush=True)


if __name__ == "__main__":
    main()

