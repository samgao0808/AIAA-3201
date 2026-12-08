"""Extract only the convolution trunk used by LPIPS-VGG v0.1."""
import argparse
import hashlib
from io import BytesIO
from pathlib import Path

import torch

VGG16_SHA256 = "397923af8e79cdbb6a7127f12361acd7a2f83e06b05044ddf496e83de57a5bf0"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("vgg16", type=Path)
    parser.add_argument("trunk", type=Path)
    args = parser.parse_args()
    if args.trunk.exists():
        raise FileExistsError(args.trunk)
    raw = args.vgg16.read_bytes()
    if hashlib.sha256(raw).hexdigest() != VGG16_SHA256:
        raise ValueError("Torchvision VGG16 checkpoint checksum mismatch")
    weights = torch.load(BytesIO(raw), map_location="cpu", weights_only=True)
    boundaries = (4, 9, 16, 23, 30)
    trunk = {}
    for key, tensor in weights.items():
        if key.startswith("features."):
            _, index, parameter = key.split(".")
            block = next(i for i, end in enumerate(boundaries, 1) if int(index) < end)
            trunk[f"slice{block}.{index}.{parameter}"] = tensor
    if len(trunk) != 26:
        raise ValueError("Unexpected VGG16 trunk size")
    output = args.trunk.with_suffix(".incomplete")
    torch.save(trunk, output)
    output.replace(args.trunk)


if __name__ == "__main__":
    main()
