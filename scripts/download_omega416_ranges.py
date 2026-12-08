"""Finish an existing Omega checkpoint prefix with verified public HTTP ranges."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
CHUNK = 64 * 1024 * 1024


def fetch(url, start, end, total, directory):
    final = directory / f"{start}-{end}.range"
    length = end - start + 1
    if final.is_file() and final.stat().st_size == length:
        return final
    partial = final.with_suffix(".partial")
    for _ in range(5):
        result = subprocess.run(["curl", "-fsSL", "--http1.1", "--connect-timeout", "15",
                                 "--max-time", "120", "-r", f"{start}-{end}", "-D", "-",
                                 "-o", str(partial), url], stdout=subprocess.PIPE, check=False)
        headers = result.stdout.decode("latin-1")
        ranges = re.findall(r"^content-range: bytes (\d+)-(\d+)/(\d+)\s*$", headers, re.M | re.I)
        if result.returncode == 0 and ranges and tuple(map(int, ranges[-1])) == (start, end, total):
            if partial.stat().st_size == length:
                partial.replace(final)
                print(f"Verified range {start}-{end}", flush=True)
                return final
    raise RuntimeError(f"Download failed for bytes {start}-{end}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("prefix", type=Path, help="Existing contiguous .partial file, with no active writer")
    parser.add_argument("--prefix-bytes", type=int, help="Reuse ranges from a previously verified prefix boundary")
    args = parser.parse_args()
    metadata = json.loads((ROOT / "provenance/omega416_modelscope.json").read_text())
    total = metadata["size_bytes"]
    url = metadata["download_url"].replace("/resolve/master/", f"/resolve/{metadata['mirror_file_revision']}/")
    prefix = args.prefix
    final = prefix.with_suffix("")
    if final.exists():
        raise FileExistsError(final)
    start = args.prefix_bytes if args.prefix_bytes is not None else prefix.stat().st_size
    if not 0 <= start <= min(total, prefix.stat().st_size):
        raise ValueError("Existing prefix exceeds expected checkpoint size")
    directory = prefix.parent / f"ranges-from-{start}"
    directory.mkdir(exist_ok=True)
    starts = range(start, total, CHUNK)
    with ThreadPoolExecutor(max_workers=4) as pool:
        files = list(pool.map(lambda x: fetch(url, x, min(x + CHUNK, total) - 1, total, directory), starts))
    digest = hashlib.sha256()
    assembled = directory / "assembled.pt"
    with assembled.open("wb") as out:
        for path in (prefix, *files):
            with path.open("rb") as stream:
                remaining = start if path == prefix else path.stat().st_size
                while remaining:
                    block = stream.read(min(remaining, 8 * 1024 * 1024))
                    if not block:
                        raise ValueError(f"Unexpected EOF: {path}")
                    remaining -= len(block)
                    digest.update(block)
                    out.write(block)
    if assembled.stat().st_size != total or digest.hexdigest() != metadata["sha256"]:
        raise ValueError("Assembled file fails length or SHA256 verification")
    assembled.replace(final)
    print(f"{final}: OK ({total} bytes, {digest.hexdigest()})", flush=True)


if __name__ == "__main__":
    main()
