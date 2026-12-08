"""Render and fit a fixed i3dgs scene with real and optional GeoQuery supervision."""

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation, Slerp
import torch
import torch.nn.functional as F
from geometry_prior import correlation_loss

from args import get_args
from fused_ssim import fused_ssim
from part3_geometry import project_into_reference
from scene.optimizers import SparseGaussianAdam
from scene.scene_model import SceneModel


ALPHA_MIN = 0.75
DEPTH_REL_TOL = 0.12
COLOR_TOL = 0.22
UNKNOWN_WEIGHT = 0.15
PSEUDO_WEIGHT = 0.30


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def tensor(rgb):
    return torch.tensor(np.asarray(rgb).copy(), device="cuda").permute(2, 0, 1).float() / 255


def load_image(path):
    with Image.open(path) as image:
        return tensor(image.convert("RGB"))


def save_image(path, rgb):
    Image.fromarray((rgb.clamp(0, 1).mul(255).round().byte().permute(1, 2, 0).cpu().numpy())).save(path)


def save_mask(path, mask):
    Image.fromarray(mask.mul(255).round().byte().cpu().numpy()).save(path)


def scene_for(args):
    sys.argv = ["part3_scene", "-s", str(args.split / "sparse"), "--viewer_mode", "none", "--test_hold", "-1"]
    native = get_args()
    scene = SceneModel.from_scene(str(args.source), native)
    assert (scene.hierarchy.parent == -1).all(), "Use a leaf-only sparse checkpoint"
    width, height = scene.width, scene.height
    assert [width, height] == read_json(args.split / "split.json")["image_size"]
    sparse = read_json(args.split / "split.json")["sparse"]
    metadata = read_json(args.source / "metadata.json")
    frames = {kf["info"]["name"]: kf for kf in metadata["keyframes"]}
    assert len(frames) >= 3 and set(frames) <= set(sparse)
    names = [name for name in sparse if name in frames]
    poses = {name: np.linalg.inv(np.asarray(frames[name]["Rt"])) for name in names}
    return scene, native, metadata, poses, sparse


def pose_tensor(c2w):
    return torch.tensor(np.linalg.inv(c2w).T.copy(), device="cuda", dtype=torch.float32)


def interpolate(a, b):
    mid = np.eye(4)
    mid[:3, :3] = Slerp([0., 1.], Rotation.from_matrix([a[:3, :3], b[:3, :3]]))([.5]).as_matrix()[0]
    mid[:3, 3] = (a[:3, 3] + b[:3, 3]) / 2
    return mid


def render(scene, c2w, white=False):
    bg = torch.ones(3, device="cuda") if white else torch.zeros(3, device="cuda")
    return scene.render(scene.width, scene.height, pose_tensor(c2w), 1., bg)


@torch.no_grad()
def scene_depth(scene, c2w):
    black = render(scene, c2w)
    white = render(scene, c2w, white=True)
    alpha = (1 - (white["render"] - black["render"]).mean(dim=0)).clamp(0, 1)
    inv = black["invdepth"].squeeze()
    valid = torch.isfinite(inv) & (inv > 1e-8) & (alpha >= ALPHA_MIN)
    depth = torch.where(valid, alpha / inv.clamp_min(1e-8), 0.)
    return black["render"], depth, alpha


@torch.no_grad()
def prepare(args):
    scene, _, _, poses, sparse = scene_for(args)
    torch.cuda.reset_peak_memory_stats()
    args.output.mkdir()
    known = list(poses)
    focal = scene.f.item()
    assert np.isfinite(focal) and focal > 0
    intrinsics = [[focal, 0., (scene.width - 1) / 2], [0., focal, (scene.height - 1) / 2], [0., 0., 1.]]
    # Images remain at the i3dgs working resolution; each model call processes
    # a virtual rendering and one registered real reference at the same size.
    assert scene.width % 8 == scene.height % 8 == 0
    refs = {}
    for name, pose in poses.items():
        real = load_image(args.split / "sparse/images" / name)
        assert real.shape[-2:] == (scene.height, scene.width)
        _, depth, _ = scene_depth(scene, pose)
        refs[name] = (depth, real)
    entries = []
    for index, (left, right) in enumerate(zip(known, known[1:])):
        name = f"view_{index:03d}"
        target = interpolate(poses[left], poses[right])
        rendering, depth, alpha = scene_depth(scene, target)
        pair = [project_into_reference(depth, target, poses[ref], *refs[ref], intrinsics, DEPTH_REL_TOL) for ref in (left, right)]
        chosen = (left, right)[int(pair[1][1]["consistent"].sum().item() > pair[0][1]["consistent"].sum().item())]
        p = args.output
        save_image(p / f"{name}_render.png", rendering)
        save_image(p / f"{name}_ref.png", refs[chosen][1])
        arrays = {"reference_depth": refs[chosen][0].cpu().numpy(), "target_depth": depth.cpu().numpy(),
                  "target_alpha": alpha.cpu().numpy(),
                  "warped_rgb": np.stack([rgb.cpu().numpy() for rgb, _ in pair])}
        arrays.update({key: np.stack([record[key].cpu().numpy() for _, record in pair])
                       for key in pair[0][1]})
        np.savez_compressed(p / f"{name}_depth.npz", **arrays)
        entries.append({"name": name, "render": f"{name}_render.png", "reference_image": f"{name}_ref.png",
                        "geometry": f"{name}_depth.npz", "target_c2w": target.tolist(),
                        "reference_c2w": poses[chosen].tolist(), "reference_name": chosen,
                        "pair_names": [left, right], "intrinsics": intrinsics,
                        "geometric_overlap": [record["consistent"].float().mean().item() for _, record in pair],
                        "reference_depth_valid_fraction": (refs[chosen][0] > 0).float().mean().item(),
                        "zero_alpha_fraction": (alpha < 1e-5).float().mean().item(),
                        "low_alpha_fraction": (alpha < ALPHA_MIN).float().mean().item()})
    write_json(args.output / "views.json", {"seed": args.seed, "views": entries,
               "input_sparse_names": sparse, "registered_real_names": known,
               "unregistered_sparse_names": [n for n in sparse if n not in poses],
               "size": [scene.width, scene.height], "alpha_min": ALPHA_MIN,
               "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
               "scene_checkpoint": str(args.source),
               "depth_convention": "alpha-normalized rendered inverse camera-Z, expressed in model-world units"})


def confidence(generated, geometry):
    expected = torch.tensor(geometry["warped_rgb"], device="cuda")
    consistent = torch.tensor(geometry["consistent"], device="cuda")
    depth_conflict = torch.tensor(geometry["depth_conflict"], device="cuda").any(dim=0)
    occluded = torch.tensor(geometry["occluded"], device="cuda").any(dim=0)
    projected = torch.tensor(geometry["in_bounds_with_depth"], device="cuda").any(dim=0)
    discrepancy = (expected - generated[None]).abs().mean(dim=1)
    supported = consistent.any(dim=0)
    color_conflict = (consistent & (discrepancy > COLOR_TOL)).any(dim=0)
    error = torch.where(consistent, discrepancy, 0.).amax(dim=0)
    unknown = ~projected
    occluded_only = occluded & ~supported & ~depth_conflict
    weight = torch.where(supported, (1 - error / COLOR_TOL).clamp(0, 1), 0.)
    weight = torch.where(unknown, UNKNOWN_WEIGHT, weight)
    weight = torch.where(depth_conflict | color_conflict, 0., weight)
    return weight, {
        "projected_fraction": projected.float().mean().item(),
        "depth_agreeing_fraction": supported.float().mean().item(),
        "unknown_fraction": unknown.float().mean().item(),
        "occluded_only_fraction": occluded_only.float().mean().item(),
        "depth_conflict_fraction": depth_conflict.float().mean().item(),
        "color_conflict_fraction": color_conflict.float().mean().item(),
        "accepted_fraction": (weight > 0).float().mean().item(),
    }


def enable_fixed_topology_updates(scene, defaults):
    hierarchy = scene.hierarchy
    scene.inference_mode = hierarchy.inference_mode = False
    keys = {"xyz": defaults.position_lr, "f_dc": defaults.feature_lr, "f_rest": defaults.feature_lr / 20,
            "scaling": defaults.scaling_lr, "rotation": defaults.rotation_lr, "opacity": defaults.opacity_lr}
    params = {name: hierarchy.active_gaussians[name] for name in keys}
    # Keep the original i3dgs renderer and Adam kernel. All branches restart
    # Adam from the same PLY at each round; cameras/intrinsics remain fixed.
    for name, param in params.items():
        param["val"] = param["val"][:hierarchy.active_gaussians_count].contiguous().clone().requires_grad_(True)
        param["lr"] = keys[name]
    hierarchy.active_gaussians_capacity = hierarchy.active_gaussians_count
    return SparseGaussianAdam(params, betas=(defaults.adam_beta1, defaults.adam_beta2))


@torch.no_grad()
def training_error(scene, real):
    errors=[]
    for _,camera,target in real:
        prediction=render(scene,camera)['render']
        errors.append((prediction-target).square().mean().item())
    return {'mean_mse':float(np.mean(errors)), 'psnr_of_mean_mse':float(-10*np.log10(np.mean(errors)))}


def fit(args):
    scene, defaults, metadata, poses, _ = scene_for(args)
    optimizer = enable_fixed_topology_updates(scene, defaults)
    priors=np.load(args.priors)
    depth_targets={name:torch.tensor(priors[name],device='cuda') for name in poses}
    depth_masks={name:torch.tensor(priors[name+'__mask'],device='cuda') for name in poses}
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    args.output.mkdir()
    real = [(name, pose, load_image(args.split / "sparse/images" / name)) for name, pose in poses.items()]
    pseudo, confidence_stats = [], []
    if args.arm != "replay":
        batch = args.generated
        payload = read_json(batch / "views.json")
        for entry in payload["views"]:
            name = entry["name"]
            path = batch / "generated" / (name + ".png")
            target = load_image(path)
            with np.load(batch / entry["geometry"]) as geometry:
                weights, consistency = confidence(target, geometry)
                alpha = torch.tensor(geometry["target_alpha"], device="cuda")
                consistency["low_alpha_positive_weight_fraction"] = ((alpha < ALPHA_MIN) & (weights > 0)).float().mean().item()
                consistency["zero_alpha_positive_weight_fraction"] = ((alpha < 1e-5) & (weights > 0)).float().mean().item()
            save_mask(args.output / f"{name}_confidence.png", weights)
            confidence_stats.append({"view": name, **consistency,
                                     "effective_pixel_fraction": weights.mean().item()})
            if args.arm == "direct":
                weights = torch.ones_like(weights)
            assert torch.isfinite(weights).all() and (weights > 0).any(), name
            pseudo.append((name, np.asarray(entry["target_c2w"]), target, weights))
        assert pseudo
    initial_count = scene.hierarchy.active_gaussians_count
    initial_xyz = scene.xyz.detach().clone()
    initial_colors = scene.f_dc.detach().clone()
    rng = np.random.default_rng(args.seed)
    bg_rng = torch.Generator(device="cuda").manual_seed(args.seed)
    draws = {"real": {}, "pseudo": {}}
    losses = []
    first_pseudo_gradient = None
    auxiliary_count = 0
    first_aux_gradient = None
    train_before = training_error(scene, real)
    for step in range(args.steps):
        primary_index = int(rng.integers(len(real)))
        extra_index = int(rng.integers(len(real)))
        pseudo_index = int(rng.integers(max(1, len(poses)-1)))
        name, camera, target = real[primary_index]
        draws['real'][name] = draws['real'].get(name, 0) + 1
        optimizer.zero_grad()
        bg = torch.rand(3, device='cuda', generator=bg_rng)
        pack = scene.render(scene.width, scene.height, pose_tensor(camera), 1., bg)
        prediction = pack['render']
        real_loss = ((1-defaults.lambda_dssim)*(prediction-target).abs().mean()
                     + defaults.lambda_dssim*(1-fused_ssim(prediction[None], target[None])))
        real_loss.backward(retain_graph=(step%5==0))
        if step%5==0:
            depth_loss=args.depth_weight*correlation_loss(pack['invdepth'].squeeze(),depth_targets[name],depth_masks[name])
            geom_params=[scene.hierarchy.active_gaussians[k]['val'] for k in ('xyz','opacity')]
            depth_grads=torch.autograd.grad(depth_loss,geom_params,allow_unused=True)
            for param,grad in zip(geom_params,depth_grads):
                if grad is not None:
                    assert torch.isfinite(grad).all()
                    if param.grad is None: param.grad=grad
                    else: param.grad.add_(grad)
        visible = pack['visibility_filter'].clone()
        aux_loss = torch.zeros((), device='cuda')
        if step % 10 in {3,6,9}:
            auxiliary_count += 1
            if args.arm == 'replay':
                aux_name, aux_camera, aux_target = real[extra_index]
                weight = torch.ones_like(aux_target[0])
                kind = 'aux_real'
            else:
                aux_name, aux_camera, aux_target, weight = pseudo[pseudo_index % len(pseudo)]
                kind = 'pseudo'
            draws.setdefault(kind,{})[aux_name] = draws.setdefault(kind,{}).get(aux_name,0)+1
            extra = scene.render(scene.width, scene.height, pose_tensor(aux_camera),1.,bg)
            # Normalize only over accepted weighted pixels, not all pixels.
            denom = (3*weight.sum()).clamp_min(1e-8)
            aux_loss = PSEUDO_WEIGHT*((extra['render']-aux_target).abs()*weight[None]).sum()/denom
            if args.arm == 'appearance':
                params = [scene.hierarchy.active_gaussians[k]['val'] for k in ('f_dc','f_rest')]
                grads = torch.autograd.grad(aux_loss, params, allow_unused=True)
                for param, grad in zip(params,grads):
                    if grad is not None:
                        if param.grad is None: param.grad = grad
                        else: param.grad.add_(grad)
            else:
                aux_loss.backward()
            visible |= extra['visibility_filter']
            if first_aux_gradient is None:
                first_aux_gradient = float(aux_loss.detach())
        optimizer.step(visible, initial_count)
        if step in (0,args.steps-1) or (step+1)%100==0:
            losses.append({'step':step+1,'real_loss':real_loss.item(),'aux_loss':aux_loss.item()})
    train_after = training_error(scene, real)
    torch.cuda.synchronize()
    assert scene.hierarchy.active_gaussians_count == initial_count
    assert sum(draws['real'].values()) == args.steps
    assert auxiliary_count == args.steps*3//10
    assert torch.isfinite(scene.xyz).all()
    xyz_change = (scene.xyz.detach() - initial_xyz).abs().mean().item()
    dc_change = (scene.f_dc.detach() - initial_colors).abs().mean().item()
    assert max(xyz_change, dc_change) > 0.
    scene.hierarchy.save_ply(str(args.output / "hierarchy.ply"))
    metadata["part3"] = {"arm": args.arm, "seed": args.seed, "steps": args.steps}
    write_json(args.output / "metadata.json", metadata)
    write_json(args.output / "fit.json", {"arm": args.arm, "updates": args.steps, "draws": draws,
               "auxiliary_count": auxiliary_count, "train_before": train_before, "train_after": train_after,
               "depth_weight": args.depth_weight, "depth_interval": 5, "depth_gradient_keys": ["xyz","opacity"], "mask_normalized": True, "pseudo_appearance_only": args.arm == "appearance",
               "confidence": confidence_stats, "loss_samples": losses, "gaussian_nodes": initial_count,
               "first_pseudo_gradient": first_pseudo_gradient,
               "mean_absolute_xyz_change": xyz_change, "mean_absolute_dc_change": dc_change,
               "seconds": perf_counter() - start, "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
               "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("prepare", "fit"))
    parser.add_argument("split", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--arm", choices=("replay", "anchored", "appearance"))
    parser.add_argument("--generated", type=Path)
    parser.add_argument("--depth-weight", type=float, default=.05)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--priors", type=Path, required=True)
    args = parser.parse_args()
    if args.stage == "fit":
        assert args.arm and args.steps > 0
        assert (args.arm == "replay") == (args.generated is None)
        fit(args)
    else:
        prepare(args)


if __name__ == "__main__":
    main()
