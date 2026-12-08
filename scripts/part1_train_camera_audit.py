"""Check pose/projection conventions and render fixed training views."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from part1_3dgs import (GaussianModel, MiniCam, focal2fov, getProjectionMatrix,
                       np, render, reference_c2w, reference_to_model_w2c, torch)
from PIL import Image
from scene.cameras import Camera


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir()
    total = json.loads((args.run / "total.json").read_text())
    split = Path(total["split"])
    pose = json.loads((args.run / "pose.json").read_text())
    model = args.run / "model"
    ref = {x["image_name"]: x for x in json.loads((split / "cameras.json").read_text())}
    cams = sorted(json.loads((model / "cameras.json").read_text()), key=lambda c: c["img_name"])
    gs = GaussianModel(3)
    gs.load_ply(str(model / "point_cloud" / f"iteration_{total['iterations']}" / "point_cloud.ply"))
    pipe = SimpleNamespace(debug=False, antialiasing=False, compute_cov3D_python=False, convert_SHs_python=False)
    bg = torch.zeros(3, device="cuda")
    rotation, translation, scale = np.array(pose["rotation"]), np.array(pose["translation"]), pose["scale"]
    rows = []
    with torch.inference_mode():
        for index in (0, len(cams) // 2, len(cams) - 1):
            c = cams[index]
            name, w, h = c["img_name"], c["width"], c["height"]
            truth = np.array(Image.open(split / "train" / name).convert("RGB"))
            matrix = np.eye(4)
            matrix[:3, :3], matrix[:3, 3] = c["rotation"], c["position"]
            converted = matrix.copy()
            converted[:3, :3] = rotation @ matrix[:3, :3]
            converted[:3, 3] = scale * rotation @ matrix[:3, 3] + translation
            fitted = reference_to_model_w2c(converted, scale, rotation, translation)
            assert np.max(np.abs(fitted - np.linalg.inv(matrix))) < 1e-7
            r = ref[name]
            row = {"name": name, "sim3_roundtrip_max_error": float(np.max(np.abs(fitted - np.linalg.inv(matrix))))}
            for label, w2c, fx, fy, cx, cy in (
                ("estimated", np.linalg.inv(matrix), c["fx"], c["fy"], .5, .5),
                ("reference", reference_to_model_w2c(reference_c2w(r), scale, rotation, translation),
                 r["fx"] * w, r["fy"] * h, r["cx"], r["cy"]),
            ):
                view = torch.tensor(w2c.T.copy(), device="cuda", dtype=torch.float32)
                fovx, fovy = focal2fov(fx, w), focal2fov(fy, h)
                proj = getProjectionMatrix(.01, 100., fovx, fovy)
                proj[0, 2], proj[1, 2] = 2 * cx - 1, 2 * cy - 1
                camera = MiniCam(w, h, fovy, fovx, .01, 100., view, view @ proj.T.cuda())
                rendered = render(camera, gs, pipe, bg)["render"]
                if label == "estimated":
                    stock = Camera((w, h), c["id"], w2c[:3, :3].T, w2c[:3, 3], fovx, fovy,
                                   None, Image.fromarray(truth), None, name, c["id"], data_device="cpu")
                    stock_rgb = render(stock, gs, pipe, bg)["render"]
                    delta = (stock_rgb - rendered).abs().max().item()
                    row["stock_camera_render_max_delta"] = delta
                    if delta >= 1e-4:
                        raise ValueError(f"Stock training camera projection mismatch for {name}: {delta}")
                rgb = rendered.permute(1, 2, 0).cpu().numpy()
                error = np.mean((rgb - truth / 255.) ** 2)
                row[label + "_psnr"] = float(-10 * np.log10(max(error, 1e-12)))
                Image.fromarray((rgb * 255).round().astype("uint8")).save(args.output / f"{label}_{name}")
            Image.fromarray(truth).save(args.output / f"input_{name}")
            rows.append(row)
    (args.output / "audit.json").write_text(json.dumps(rows, indent=2) + "\n")
    print(rows)


if __name__ == "__main__":
    main()
