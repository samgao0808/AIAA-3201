"""Run the pinned GeoQuery refiner on serialized training-side geometry, serially."""

import argparse
from contextlib import ExitStack
import json
import sys
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from transformers import AutoTokenizer, CLIPTextModel
from diffusers import AutoencoderKL, DDPMScheduler

from geoquery_unet import UNet2DConditionModel
from model import GeoQuery


def local_loader(original, sd, load_weights, diffusers=False):
    def load(model_id, *args, **kwargs):
        if model_id != "stabilityai/sd-turbo":
            raise ValueError(f"Unexpected external model dependency: {model_id}")
        if load_weights:
            kwargs["variant"] = "fp16"
            kwargs["use_safetensors"] = True
            # Load public half-precision assets, keep inference in float32 to
            # match the published checkpoint and float32 correspondence kernels.
            kwargs["torch_dtype"] = torch.float32
            if diffusers:
                kwargs["low_cpu_mem_usage"] = False
        return original(str(sd), *args, local_files_only=True, **kwargs)
    return load


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("assets", type=Path)
    parser.add_argument("batch", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--slice-attention", action="store_true", help="Retry numerical-equivalent attention slicing after CUDA OOM")
    args = parser.parse_args()
    batch = args.batch.resolve()
    assets = args.assets.resolve()
    sd = assets / "sd-turbo"
    checkpoint = assets / "geoquery_inference.pt"
    payload = json.loads((batch / "views.json").read_text())
    views = payload["views"][:args.limit]
    assert views
    output = batch / "generated"
    output.mkdir()
    start = perf_counter()
    torch.cuda.reset_peak_memory_stats()
    # The pin uses fixed model IDs even for offline checkpoint-backed inference.
    with ExitStack() as stack:
        for cls, weights, is_diffusers in (
            (AutoTokenizer, False, False), (DDPMScheduler, False, False),
            (CLIPTextModel, True, False), (UNet2DConditionModel, True, True), (AutoencoderKL, True, True),
        ):
            stack.enter_context(patch.object(cls, "from_pretrained",
                                             local_loader(cls.from_pretrained, sd, weights, is_diffusers)))
        refiner = GeoQuery(pretrained_path=str(checkpoint), timestep=199, neighborhood_size=3, low_res_only=True)
    refiner.eval()
    refiner.set_eval()
    if args.slice_attention:
        refiner.unet.set_attention_slice("auto")
        refiner.vae.enable_slicing()
    inference_fields = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    loaded_counts = {}
    for field, module in (("state_dict_geo_modules", refiner.geo_modules),
                          ("state_dict_unet", refiner.unet), ("state_dict_vae", refiner.vae)):
        supplied = inference_fields[field]
        realized = module.state_dict()
        assert len(supplied) > 0
        if field == "state_dict_geo_modules":
            assert supplied.keys() == realized.keys()
        for name, expected in supplied.items():
            actual = realized[name].detach()
            assert actual.shape == expected.shape
            assert torch.equal(actual, expected.to(device=actual.device, dtype=actual.dtype)), (field, name)
        loaded_counts[field] = len(supplied)
    del inference_fields
    torch.cuda.synchronize()
    load_seconds = perf_counter() - start
    original_correspondence = refiner.prepare_correspondence
    # Exercise the actual CuPy softsplat path before supplying a scene.
    with torch.no_grad():
        h, w = 16, 24
        depth = torch.full((1, 1, h, w), 2., device="cuda")
        intrinsics = torch.tensor([[[32., 0., 11.5], [0., 32., 7.5], [0., 0., 1.]]], device="cuda")
        origin = torch.eye(4, device="cuda")[None]
        moved = origin.clone()
        moved[:, 0, 3] = 2 / 32
        same = original_correspondence(depth, intrinsics, origin, origin, h, w)
        shifted = original_correspondence(depth, intrinsics, origin, moved, h, w)
        # Upstream uses (0,0) as an invalid sentinel, so check an interior pixel.
        identity_error = (same["correspondence"][0, :, 7, 7] - 7).abs().max().item()
        shift_error = (shifted["correspondence"][0, :, 7, 7]
                       - torch.tensor([8., 7.], device="cuda")).abs().max().item()
        valid_fraction = shifted["validity_mask"].float().mean().item()
        tested_geometry = {"identity_error_pixels": identity_error, "shift_error_pixels": shift_error,
                           "shifted_valid_fraction": valid_fraction}
        print("CuPy plane geometry", tested_geometry, flush=True)
        # The upstream soft normalization adds 1e-7 even when all plane
        # depths agree and its importance is exp(-10), yielding a small bias.
        assert identity_error < .05 and shift_error < .05, tested_geometry
        assert .85 < valid_fraction < 1., tested_geometry
    measured_geometry = []

    def checked_correspondence(*inputs):
        result = original_correspondence(*inputs)
        corr = result["correspondence"]
        valid = result["validity_mask"]
        assert torch.isfinite(corr).all() and torch.isfinite(valid).all()
        fraction = valid.float().mean().item()
        assert 0 < fraction <= 1, "No GeoQuery correspondence available at this target"
        measured_geometry.append(fraction)
        return result

    refiner.prepare_correspondence = checked_correspondence
    rows = []
    for index, entry in enumerate(views):
        seed = payload["seed"] + index
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        with Image.open(batch / entry["render"]) as image:
            target = image.convert("RGB")
        with Image.open(batch / entry["reference_image"]) as image:
            reference = image.convert("RGB")
        depth = np.load(batch / entry["geometry"])["reference_depth"]
        w, h = target.size
        assert target.size == reference.size == (depth.shape[1], depth.shape[0])
        assert w % 8 == h % 8 == 0
        assert np.isfinite(depth).all() and (depth > 0).any()
        with torch.no_grad():
            result, elapsed = refiner.sample(
                target_image=target, reference_image=reference, reference_depth=depth,
                K=np.array(entry["intrinsics"], dtype=np.float32),
                reference_pose=np.array(entry["reference_c2w"], dtype=np.float32),
                target_pose=np.array(entry["target_c2w"], dtype=np.float32),
                prompt="remove degradation",
            )
        assert result.size == (w, h) and result.mode == "RGB"
        path = output / (entry["name"] + ".png")
        result.save(path)
        delta = np.abs(np.asarray(result, dtype=np.float32) - np.asarray(target, dtype=np.float32)).mean() / 255
        assert np.isfinite(delta) and delta > 0
        rows.append({"name": entry["name"], "forward_seconds": elapsed, "mean_abs_rgb_change": float(delta),
                     "seed": seed, "input_width": w, "input_height": h,
                     "geoquery_correspondence_fraction": measured_geometry[-1]})
    torch.cuda.synchronize()
    (batch / "generation.json").write_text(json.dumps({
        "gpu": torch.cuda.get_device_name(0), "load_seconds": load_seconds,
        "process_seconds": perf_counter() - start,
        "allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
        "views": rows, "window_size": 3, "low_res_only": True, "cuPy_synthetic_plane_check": tested_geometry,
        "exact_keys_and_values_loaded": loaded_counts, "attention_slicing": args.slice_attention,
    }, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    try:
        main()
    except torch.cuda.OutOfMemoryError as error:
        print(error, file=sys.stderr)
        raise SystemExit(42) from error
