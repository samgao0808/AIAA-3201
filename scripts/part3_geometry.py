"""Differentiation-free, pixel-centred geometry used for virtual views."""

import numpy as np
import torch
import torch.nn.functional as F


@torch.no_grad()
def project_into_reference(target_depth, target_pose, ref_pose, ref_depth, ref_rgb, intrinsics, depth_rel_tol):
    height, width = target_depth.shape
    y, x = torch.meshgrid(torch.arange(height, device=target_depth.device, dtype=torch.float32),
                          torch.arange(width, device=target_depth.device, dtype=torch.float32), indexing="ij")
    matrix = torch.tensor(intrinsics, device=target_depth.device, dtype=torch.float32)
    pixels = torch.stack((x, y, torch.ones_like(x))).reshape(3, -1)
    xyz = torch.linalg.solve(matrix, pixels) * target_depth.reshape(1, -1)
    transform = torch.tensor(np.linalg.solve(ref_pose, target_pose), device=target_depth.device, dtype=torch.float32)
    projected = transform[:3, :3] @ xyz + transform[:3, 3:4]
    z = projected[2].reshape(height, width)
    uv = matrix @ projected
    px, py = (uv[:2] / uv[2:].clamp_min(1e-8)).reshape(2, height, width)
    grid = torch.stack((2 * px / (width - 1) - 1, 2 * py / (height - 1) - 1), dim=-1)[None]
    source_depth = F.grid_sample(ref_depth[None, None], grid, mode="nearest", align_corners=True)[0, 0]
    colors = F.grid_sample(ref_rgb[None], grid, align_corners=True)[0]
    valid = (target_depth > 0) & (z > 0) & (source_depth > 0) & (px >= 0) & (px <= width - 1) & (py >= 0) & (py <= height - 1)
    margin = depth_rel_tol * source_depth
    consistent = valid & ((source_depth - z).abs() <= margin)
    occluded = valid & (z > source_depth + margin)
    conflict = valid & (z < source_depth - margin)
    return colors, {"in_bounds_with_depth": valid, "consistent": consistent,
                    "occluded": occluded, "depth_conflict": conflict}
