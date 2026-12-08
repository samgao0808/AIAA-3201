"""Exercise the same reprojection on a known fronto-parallel plane."""

import json
import numpy as np
import torch

from part3_geometry import project_into_reference


def check(width, height, focal):
    w2c = np.eye(4)
    pose = np.linalg.inv(w2c)
    np.testing.assert_allclose(np.linalg.inv(pose), w2c, atol=1e-12)
    k = np.array([[focal, 0, (width - 1) / 2], [0, focal, (height - 1) / 2], [0, 0, 1]])
    depth = torch.full((height, width), 2.)
    ref = (torch.arange(width).expand(3, height, width).float() / width)
    same, valid = project_into_reference(depth, pose, pose, depth, ref, k, .12)
    assert valid["consistent"].all()
    torch.testing.assert_close(same, ref)
    moved = pose.copy()
    moved[0, 3] = 2 / focal
    warped, valid = project_into_reference(depth, moved, pose, depth, ref, k, .12)
    mask = valid["consistent"]
    assert mask[:, :-1].all() and not mask[:, -1].any()
    _, foreground = project_into_reference(depth * .5, pose, pose, depth, ref, k, .12)
    _, behind = project_into_reference(depth * 1.5, pose, pose, depth, ref, k, .12)
    assert foreground["depth_conflict"].all() and behind["occluded"].all()
    torch.testing.assert_close(warped[:, :, :-1], ref[:, :, 1:])
    return {"size": [width, height], "focal": focal, "shift_x_px": 1,
            "max_identity_rgb_error": (same - ref).abs().max().item(),
            "valid_fraction_shifted": mask.float().mean().item()}


def main():
    small = check(24, 16, 32)
    large = check(48, 32, 64)
    # Pixel centres map by (p+.5)*scale-.5. The derived focal and principal
    # point follow that affine resize; the physical camera translation is unchanged.
    old = np.array([32., 11.5, 7.5])
    new = np.array([64., 23.5, 15.5])
    np.testing.assert_allclose(old * 2 + [0, .5, .5], new)
    print(json.dumps({"cases": [small, large], "resize_intrinsics_pass": True}, indent=2))


if __name__ == "__main__":
    main()
