"""Verify the public GeoQuery checkpoint and copy its inference fields."""

import argparse
import hashlib
import json
from pathlib import Path

import torch


def main():
    p = argparse.ArgumentParser()
    p.add_argument("assets", type=Path)
    args = p.parse_args()
    manifest = json.loads((args.assets / "weights_tree.json").read_text())
    entry = next(x for x in manifest if x["path"] == "geoquery_window_size3_down1.pkl")
    path = args.assets / entry["path"]
    with path.open("rb") as f:
        assert path.stat().st_size == entry["size"]
        assert hashlib.file_digest(f, "sha256").hexdigest() == entry["lfs"]["oid"]
    model = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    names = ("rank_vae", "vae_lora_target_modules", "state_dict_vae", "state_dict_unet", "state_dict_geo_modules")
    compact = {key: model[key] for key in names}
    assert all(compact[key] for key in names)
    path = args.assets / "geoquery_inference.pt"
    temporary = path.with_suffix(".partial")
    torch.save(compact, temporary)
    temporary.replace(path)
    print({key: len(compact[key]) for key in names if isinstance(compact[key], dict)})
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    manifest = {"source_sha256": entry["lfs"]["oid"], "compact_sha256": digest,
                "compact_bytes": path.stat().st_size, "selected_keys": list(names)}
    (args.assets / "inference_checkpoint.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(path, path.stat().st_size, digest)


if __name__ == "__main__":
    main()
