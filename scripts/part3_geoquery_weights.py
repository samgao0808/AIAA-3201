"""Fetch public, revision-pinned GeoQuery inference dependencies with verified ranges."""

from concurrent.futures import ThreadPoolExecutor
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

from download_omega416_ranges import fetch


ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "runs/deps/geoquery"
PART_SIZE = 32 * (1 << 20)
SD_ID = "stabilityai/sd-turbo"
GEO_ID = "DIG-UESTC/GeoQuery"
SD_REVISION = "b261bac6fd2cf515557d5d0707481eafa0485ec2"
GEO_REVISION = "78862f07c9711f6b384215073838a90be457365e"
GEO_FILE = "geoquery_window_size3_down1.pkl"


def digest_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for piece in iter(lambda: stream.read(8 << 20), b""):
            digest.update(piece)
    return digest.hexdigest()


def download(source, path, length, sha, pool):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        assert path.stat().st_size == length and (sha is None or digest_file(path) == sha), path
        return
    partial = path.with_name(f"{path.name}.partial")
    if sha is None:
        subprocess.run(["curl", "-fsSL", "--connect-timeout", "15", "--max-time", "90",
                        "--retry", "2", source, "-o", str(partial)], check=True)
    else:
        directory = path.with_name(f"{path.name}.ranges")
        directory.mkdir(exist_ok=True)
        starts = range(0, length, PART_SIZE)
        parts = list(pool.map(lambda start: fetch(source, start, min(start + PART_SIZE, length) - 1,
                                                  length, directory), starts))
        with partial.open("wb") as output:
            for part in parts:
                with part.open("rb") as stream:
                    shutil.copyfileobj(stream, output, length=8 << 20)
        assert digest_file(partial) == sha, path
    assert partial.stat().st_size == length, path
    partial.replace(path)
    print(f"Verified {path.name} ({length} bytes)", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=("geoquery", "sd-turbo"), required=True)
    args = parser.parse_args()
    sd = json.loads((DEST / "sd_turbo_metadata.json").read_text())
    assert sd["sha"] == SD_REVISION
    selected = {"scheduler/scheduler_config.json", "text_encoder/config.json", "vae/config.json", "unet/config.json",
                "text_encoder/model.fp16.safetensors", "vae/diffusion_pytorch_model.fp16.safetensors",
                "unet/diffusion_pytorch_model.fp16.safetensors"}
    jobs = []
    for item in sd["siblings"]:
        name = item["rfilename"]
        if name in selected or name.startswith("tokenizer/"):
            jobs.append((f"https://huggingface.co/{SD_ID}/resolve/{SD_REVISION}/{name}",
                         DEST / "sd-turbo" / name, item["size"], item.get("lfs", {}).get("sha256")))
    entries = json.loads((DEST / "weights_tree.json").read_text())
    geo = next(item for item in entries if item["path"] == GEO_FILE)
    jobs.insert(0, (f"https://huggingface.co/{GEO_ID}/resolve/{GEO_REVISION}/{GEO_FILE}", DEST / GEO_FILE,
                    geo["size"], geo["lfs"]["oid"]))
    jobs = jobs[:1] if args.only == "geoquery" else jobs[1:]
    with ThreadPoolExecutor(max_workers=6 if args.only == "geoquery" else 4) as pool:
        for job in jobs:
            download(*job, pool)
    (DEST / f"{args.only}_files.json").write_text(json.dumps(
        [{"url": url, "path": str(path.relative_to(DEST)), "bytes": length, "sha256": digest_file(path)}
         for url, path, length, _ in jobs], indent=2) + "\n")


if __name__ == "__main__":
    main()
