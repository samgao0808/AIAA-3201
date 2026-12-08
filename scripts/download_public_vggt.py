"""Download and verify the official public VGGT-1B model.pt using HTTP ranges."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import re
import subprocess
import time

URL = "https://huggingface.co/facebook/VGGT-1B/resolve/main/model.pt"
SIZE = 5026874952
SHA256 = "d15bf50a8615c8225ed48b51ea5cac673d82442ec0309036df555a053253afe0"
CHUNK = 8 * 1024 * 1024


def download(part_dir, first, last, deadline):
    part = part_dir / f"{first:010d}-{last:010d}.part"
    size = last - first + 1
    if part.is_file() and part.stat().st_size == size:
        return part
    tmp = part.with_suffix(".incomplete")
    headers = part.with_suffix(".headers")
    for attempt in range(6):
        seconds = min(180, int(deadline - time.monotonic()))
        if seconds < 1:
            break
        proc = subprocess.run([
            "curl", "--fail", "--silent", "--show-error", "--location", "--http1.1",
            "--max-time", str(seconds), "--range", f"{first}-{last}",
            "--dump-header", str(headers), "--output", str(tmp), URL,
        ], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        ranges = re.findall(r"^Content-Range:\s*bytes\s+(\d+)-(\d+)/(\d+)\s*$",
                            headers.read_text(errors="replace"), re.I | re.M) if headers.exists() else []
        headers.unlink(missing_ok=True)
        if (proc.returncode == 0 and ranges and tuple(map(int, ranges[-1])) == (first, last, SIZE)
                and tmp.is_file() and tmp.stat().st_size == size):
            tmp.replace(part)
            print(f"Verified range {first}-{last}", flush=True)
            return part
        time.sleep(min(2**attempt, max(0, deadline - time.monotonic())))
    raise RuntimeError(f"Unable to download range {first}-{last}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--deadline-minutes", type=int, default=300)
    parser.add_argument("--probe", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.deadline_minutes < 1:
        raise ValueError("deadline must be positive")
    parts = args.output.with_suffix(".ranges")
    parts.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + args.deadline_minutes * 60
    ranges = [(start, min(start + CHUNK, SIZE) - 1) for start in range(0, SIZE, CHUNK)]
    if args.probe:
        ranges = ranges[:4]
    start = time.monotonic()
    # Each worker owns its range, and a part is published only after its
    # Content-Range and byte count have been checked.
    with ThreadPoolExecutor(max_workers=4) as pool:
        downloaded = list(pool.map(lambda pair: download(parts, *pair, deadline), ranges))
    if args.probe:
        print(f"{sum(p.stat().st_size for p in downloaded)} bytes in {time.monotonic()-start:.1f}s")
        return
    digest = hashlib.sha256()
    combined = args.output.with_suffix(".joining")
    with combined.open("wb") as out:
        for part in downloaded:
            with part.open("rb") as handle:
                while chunk := handle.read(1024 * 1024):
                    digest.update(chunk)
                    out.write(chunk)
    if digest.hexdigest() != SHA256 or combined.stat().st_size != SIZE:
        raise RuntimeError("Joined checkpoint does not match official LFS metadata")
    os.replace(combined, args.output)
    print(f"Verified official SHA256: {SHA256}", flush=True)


if __name__ == "__main__":
    main()
