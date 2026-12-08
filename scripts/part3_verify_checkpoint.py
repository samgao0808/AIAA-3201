"""Audit equality between the official checkpoint and the local inference subset."""

from pathlib import Path
import json
import os
import sys

import torch


def verify(original, compact, prefix, counts):
    if isinstance(original, dict):
        assert original.keys() == compact.keys(), prefix
        for key in original:
            verify(original[key], compact[key], f"{prefix}.{key}", counts)
    elif isinstance(original, torch.Tensor):
        assert original.dtype == compact.dtype and original.shape == compact.shape, prefix
        # Byte equality also tests exact precision, NaN payloads and signed zeros.
        assert torch.equal(original.reshape(-1).view(torch.uint8), compact.reshape(-1).view(torch.uint8)), prefix
        counts["tensors"] += 1
        counts["bytes"] += original.numel() * original.element_size()
    else:
        assert original == compact, prefix
        counts["metadata_values"] += 1


def main():
    assets = Path(sys.argv[1])
    torch.set_num_threads(2)
    source = torch.load(assets / "geoquery_window_size3_down1.pkl", map_location="cpu", weights_only=True, mmap=True)
    compact = torch.load(assets / "geoquery_inference.pt", map_location="cpu", weights_only=True, mmap=True)
    expected = set(json.loads((assets / "inference_checkpoint.json").read_text())["selected_keys"])
    assert compact.keys() == expected
    omitted = sorted(source.keys() - expected)
    assert omitted == ["optimizer"], omitted
    counts_by_field = {}
    for key in compact:
        counts = {"tensors": 0, "bytes": 0, "metadata_values": 0}
        verify(source[key], compact[key], key, counts)
        counts_by_field[key] = counts
    report = {"exact_tensor_bytes_dtype_shape_match": True, "fields": counts_by_field, "omitted": omitted,
              "reason": "The upstream GeoQuery constructor and inference path never consume optimizer state.",
              "checkpoint_dtype_conversion": False}
    destination = assets / "inference_checkpoint_audit.json"
    temporary = destination.with_suffix(".partial")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, destination)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
