"""Render frozen reference cameras from an independently trained i3dgs model."""
from io import BytesIO
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import lpips
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

# Configurable HPC home root (AIAA3201_HPC_ROOT); defaults to the original cluster path.
_HPC_ROOT = os.environ.get('AIAA3201_HPC_ROOT', '/hpc/home/aiaa3201_001')
root = Path(_HPC_ROOT + '/xingjian/project4')
sys.path[:0] = [str(root / "src/i3dgs"), str(root / "baseline/teammate")]
from args import get_args
from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer
from eval_geometry import align_sim3, reference_c2w, reference_to_model_w2c
from fused_ssim import fused_ssim
from scene.scene_model import SceneModel


def render_exact(scene, args, view, w, h, fx, fy, cx, cy, canonical=False):
    centre = -(view[:3, :3] @ view[3, :3])
    scene.hierarchy.update_cut(centre, scene.render_tau)
    projection = torch.zeros((4, 4), device="cuda")
    projection[0, 0], projection[1, 1] = 2 * fx / w, 2 * fy / h
    projection[0, 2], projection[1, 2] = 2 * cx - 1, 2 * cy - 1
    near, far = args.render_near_plane, args.render_far_plane
    projection[2, 2], projection[2, 3], projection[3, 2] = far / (far-near), -far*near/(far-near), 1
    with scene.lock:
        values = scene._prepare_render_params(False, 1.0)
        if values is None:
            return torch.zeros(3, h, w, device="cuda")
        xyz, opacity, dc, rest, logscale, rotation = values
        settings = GaussianRasterizationSettings(h, w, scene.tanfovx if canonical else w/(2*fx), scene.tanfovy if canonical else h/(2*fy),
            torch.zeros(3, device="cuda"), 1.0, scene.projection_matrix if canonical else projection.T.contiguous(),
            scene.active_sh_degree, centre, False, False)
        image, _, _, _ = GaussianRasterizer(settings)(xyz, torch.zeros_like(xyz), torch.sigmoid(opacity),
            dc, rest, torch.exp(logscale), F.normalize(rotation, dim=-1), view)
        return image


def main():
    split_dir, mode, run = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
    split = json.loads((split_dir / "split.json").read_text())
    reference = {r["image_name"]: r for r in json.loads((split_dir / "cameras.json").read_text())}
    frames = json.loads((run / "metadata.json").read_text())["keyframes"]
    names = [f["info"]["name"] for f in frames]
    allowed = split["train" if mode == "full" else "sparse"]
    if len(set(names)) != len(names) or not set(names) <= set(allowed):
        raise ValueError("Registered keyframes fall outside the frozen input list")
    if len(names) < 3:
        raise ValueError("Fewer than three registered keyframes for Sim(3)")
    estimated = np.linalg.inv(np.array([f["Rt"] for f in frames]))[:, :3, 3]
    target = np.array([reference_c2w(reference[n])[:3, 3] for n in names])
    conditioning = {}
    for label, points in (("estimated", estimated), ("reference", target)):
        values = np.linalg.svd(points - points.mean(0), compute_uv=False)
        ratio = float(values[1] / values[0]) if values[0] > 0 else 0.
        conditioning[label] = {"singular_values": values.tolist(), "second_over_first": ratio}
    pose_condition = {"fit_frames": names, "fit_count": len(names), "centers": conditioning}
    (run / "pose_conditioning.json").write_text(json.dumps(pose_condition, indent=2, allow_nan=False) + "\n")
    if any(c["singular_values"][0] <= 1e-7 or c["second_over_first"] < 1e-3 for c in conditioning.values()):
        raise ValueError("Sim(3) alignment unavailable: training camera centers are coincident or nearly collinear")
    scale, rot, translation, singular = align_sim3(estimated, target)
    aligned = scale * estimated @ rot.T + translation
    error = np.linalg.norm(aligned - target, axis=1)
    pose = {"alignment": "Umeyama positive Sim(3) fitted on all registered training keyframes",
            "conditioning": pose_condition,
            "ate_rmse": float(np.sqrt(np.mean(error**2))), "covariance_singular_values": singular.tolist(),
            "scale": scale, "rotation": rot.tolist(), "translation": translation.tolist(),
            "trajectory": [{"name": n, "estimated": e.tolist(), "aligned": a.tolist(), "reference": t.tolist()}
                           for n, e, a, t in zip(names, estimated, aligned, target)]}
    (run / "pose.json").write_text(json.dumps(pose, indent=2, allow_nan=False) + "\n")
    sys.argv = ["part2_eval", "-s", str(split_dir / mode), "--viewer_mode", "none"]
    args = get_args()
    scene = SceneModel.from_scene(str(run), args)
    lp = lpips.LPIPS(net="vgg", pnet_rand=True)
    trunk_path = Path(os.environ.get("PART2_VGG_FEATURES", root / "runs/deps/vgg16_features.pt"))
    trunk = trunk_path.read_bytes()
    lp.net.load_state_dict(torch.load(BytesIO(trunk), map_location="cpu", weights_only=True), strict=True)
    lp = lp.cuda().eval()
    w, h = split["image_size"]
    output = run / "heldout"
    output.mkdir(exist_ok=True)
    rows = []
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    with torch.inference_mode():
        view = scene.keyframes[0].get_Rt().T.contiguous()
        native = scene.render(w, h, view, 1., torch.zeros(3, device="cuda"))["render"]
        exact = render_exact(scene, args, view, w, h, float(scene.f), float(scene.f), .5, .5)
        difference = (native - exact).abs()
        delta = float(difference.max())
        mean_delta = float(difference.mean())
        expected_projection = torch.zeros_like(scene.projection_matrix)
        f = float(scene.f)
        near, far = args.render_near_plane, args.render_far_plane
        expected_projection[0, 0], expected_projection[1, 1] = 2 * f / w, 2 * f / h
        expected_projection[2, 2], expected_projection[3, 2] = far/(far-near), -far*near/(far-near)
        expected_projection[2, 3] = 1
        torch.testing.assert_close(scene.projection_matrix, expected_projection, atol=1e-6, rtol=1e-6)
        # Diagnose the algebraic formula's float-rounding sensitivity separately.
        # With identical low-level projection parameters, both wrappers must agree.
        canonical = render_exact(scene,args,view,w,h,float(scene.f),float(scene.f),.5,.5,canonical=True)
        canonical_delta = (native-canonical).abs().max().item()
        q999 = torch.quantile(difference.flatten(), .999).item()
        changed_fraction = (difference > 1/255).float().mean().item()
        projection_delta = (scene.projection_matrix-expected_projection).abs().max().item()
        audit = {'max_formula_rgb_delta':delta,'mean_formula_rgb_delta':mean_delta,
                 'q999_formula_rgb_delta':q999,'above_one_byte_fraction':changed_fraction,
                 'canonical_max_delta':canonical_delta,'projection_max_delta':projection_delta,
                 'native_tanfov':[scene.tanfovx,scene.tanfovy],
                 'formula_tanfov':[w/(2*f),h/(2*f)],
                 'scoring_renderer':'Unchanged explicit projection formula'}
        (run/'projection_audit.json').write_text(json.dumps(audit,indent=2))
        print('PROJECTION_AUDIT',audit,flush=True)
        if canonical_delta >= 1e-6 or mean_delta >= 1e-5 or q999 >= 1/255:
            raise ValueError(f'Projection audit failed: {audit}')
        for name in split["test"]:
            r = reference[name]
            matrix = reference_to_model_w2c(reference_c2w(r), scale, rot, translation)
            view = torch.tensor(matrix.T.copy(), device="cuda", dtype=torch.float32)
            pred = render_exact(scene, args, view, w, h, r["fx"]*w, r["fy"]*h, r["cx"], r["cy"]).clamp(0, 1)
            with Image.open(split_dir / "test" / name) as image:
                rgb = np.array(image.convert("RGB"))
            truth = torch.tensor(rgb, device="cuda").permute(2, 0, 1).float() / 255
            mse = (pred - truth).square().mean().item()
            row = {"name": name, "psnr": float(-10*np.log10(max(mse, 1e-12))),
                   "ssim": fused_ssim(pred[None], truth[None], train=False).item(),
                   "lpips_vgg": lp(pred[None]*2-1, truth[None]*2-1).item(),
                   "black_pixel_fraction": (pred.amax(0) < .01).float().mean().item()}
            Image.fromarray((pred.permute(1, 2, 0).cpu().numpy()*255).round().astype("uint8")).save(output/name)
            rows.append(row)
    summary = {"mode": mode, "test_count": len(rows), "stock_projection_delta": delta,
               "stock_projection_mean_delta": mean_delta,
               "eval_seconds": perf_counter()-start, "peak_allocated_gib": torch.cuda.max_memory_allocated()/2**30,
               "means": {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k != "name"},
               "views": rows}
    (run / "heldout.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(summary["means"], flush=True)


if __name__ == "__main__":
    main()
