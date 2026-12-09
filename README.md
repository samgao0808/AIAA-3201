# AIAA 3201 — Project 4: Generative Sparse-View 3D Reconstruction

Code for the paper **"What Improves a Sparse Gaussian Scene? Camera Initialization,
Generated Views and Cross-View Point Insertion"** (Xingjian Li, Xiangnan Gao,
HKUST(GZ)).

We study what actually improves a sparse Gaussian scene: the camera/geometry
initializer, additional optimization, restored training views, and inserting
Gaussians supported by another real view. The repository contains the three
linked experiment parts, the frozen data/evaluation protocols, and the
visualization scripts.

- **Part 1 — Initialization with 64 views.** COLMAP, VGGT, VGGT-Ω and DA3-BASE
  estimate cameras/geometry from the same 64 inputs; each is exported to the same
  downstream Gaussian optimizer (2,000 updates, seed 0).
- **Part 2 — Unposed streaming reconstruction.** An i3dgs map accepts images
  incrementally; we follow how many updates the map receives and measure pose
  error separately from image quality.
- **Part 3 — Generated evidence and cross-view insertion.** Two rounds of GeoQuery
  restoration feed a sparse scene; we compare real-image replay, depth
  regularization, and insertion of Gaussians supported by another real view, on
  the three required scenes plus a Truck extension.

The figures in [Results](#5-results) can be inspected directly on GitHub.
Running the experiments requires the course data, the Linux/CUDA
environments, model weights and prepared inputs described below. The release
includes the experiment code and protocol records. Some launchers also
require artifacts from the original HPC layout.

## Repository layout

| Path | Contents |
|---|---|
| `scripts/` | Main experiment, evaluation, reporting and video scripts (Parts 1–3). |
| `baseline/teammate/` | Shared runtime env and baseline drivers referenced by the job scripts. |
| `provenance/` | Frozen protocol/version records read by the code, plus two local patches. |
| `docs/video_storyboard.json` | Storyboard consumed by the video scripts. |
| `phase1_trial/` | Standalone 3DGS trial setup/wrapper (gaussian-splatting). |
| `phase2_helpers/` | Environment setup, model fetching, data preparation and smoke drivers. |
| `phase3_explore/` | Real-supervision / generated-gradient isolation exploration. |
| `phase3_geometry/` | Depth-prior and cross-view point-insertion experiment. |
| `phase3_recheck/` | Multi-seed recheck of the insertion comparison. |
| `truck_protocol/` | Frozen protocol and scripts for the Truck extension. |
| `video_preview/` | Held-out / observed-only clip renderers. |
| `assets/results/` | Key comparison figures (shown below). |
| `assets/video-hkustgz/` | Presentation stills used by the video scripts. |
| `upstream/setup_upstream.sh` | Fetch all third-party sources at the pinned commits. |

The job scripts resolve the project root as the parent of `scripts/` and expect
`src/`, `envs/`, `runs/`, `cache/` and `models/` to exist at that root (created
during setup; git-ignored).

## Requirements

- Linux with an NVIDIA GPU and a CUDA toolkit compatible with PyTorch (the
  experiments were run on the course HPC GPU queue).
- A dedicated Python environment at `envs/i3dgs` (conda/micromamba). See
  `phase2_helpers/setup_env.sh` and `phase2_helpers/setup_sources.sh` for the
  exact package set (PyTorch, `pycolmap`, `trimesh`, `evo`, `e3nn`, `lpips`,
  `moviepy==1.0.3`, `numpy<2`, `plyfile==1.1.2`, headless GL libraries, etc.).
- `git`, `curl`, and a C++/CUDA compiler for the rasterization submodules.
- COLMAP available on `PATH` for the Part 1 classical baseline.

## 1. Fetch upstream sources

```bash
# From the repository root. Clones each upstream at the exact paper commit and
# applies the two recorded local patches (i3dgs bootstrap, MegaLoc FP16).
bash upstream/setup_upstream.sh
```

Pinned commits are recorded in `provenance/upstream_versions.json`,
`phase1_trial/source_versions.json`, and `scripts/part1_feedforward.py`.
`scripts/part1_feedforward.py` verifies the checked-out revision of `src/vggt`
and `src/vggt-omega` before running.

This script fetches and patches source trees. Prepare the Python/CUDA
environments separately. Part 1 Gaussian optimization also expects
`envs/geometry_mm` (or `CV4_3DGS_ENV`). Part 2/3's i3dgs launcher expects
the staged model caches and `src/source_manifest.json` from the HPC setup.
See [the cluster layout notes](#configurable-paths) before using the older
environment helpers on another machine.

## 2. Model weights

Weights are downloaded and SHA256-verified by the helper scripts; none are
committed.

| Model | Source | File | Fetch / verify |
|---|---|---|---|
| VGGT-1B | `facebook/VGGT-1B` | `model.pt` | `scripts/download_public_vggt.py`, `scripts/verify_public_vggt.sh` |
| VGGT-Ω 416 reproduce | `facebook/VGGT-Omega` (gated); ModelScope mirror `facebook/VGGT-Omega@40b83ae0` | `vggt_omega_1b_416_reproduce.pt` | `scripts/download_omega416.sh` (see `provenance/omega416_modelscope.json`) |
| DA3-BASE | `depth-anything/DA3-BASE` | `model.safetensors` | `phase2_helpers/fetch_models.py` |
| Depth-Anything-V2-Small | `depth-anything/Depth-Anything-V2-Small` | `depth_anything_v2_vits.pth` | `phase2_helpers/fetch_models.py` |
| MegaLoc | `gberton/MegaLoc` | `model.safetensors` | `phase2_helpers/fetch_models.py` |
| XFeat / LighterGlue | `verlab/accelerated_features` (submodule weights) | `xfeat.pt`, `xfeat-lighterglue.pt` | bundled in `src/i3dgs/submodules/xfeat/weights` |
| GeoQuery | `DIG-UESTC/GeoQuery@78862f0` | `geoquery_window_size3_down1.pkl` | `scripts/part3_geoquery_weights.py`, `scripts/part3_geoquery_assets_job.sh` |
| SD-Turbo (fp16) | `stabilityai/sd-turbo@b261bac` | fp16 snapshot | `scripts/part3_geoquery_assets_job.sh` |
| VGG16 (LPIPS) | torchvision hub | `vgg16-397923af.pth` → `vgg16_features.pt` | `scripts/prepare_lpips_vgg.py` |

Recorded SHA256 digests: VGGT-1B `d15bf50a…3afe0`; VGGT-Ω `e9008333…98896`
(4,576,703,488 bytes); DA3-BASE `e01067dc…78b5`; GeoQuery `3ac78edb…17ce1`.
The fetch scripts verify the full digests at download time.

## 3. Data preparation

The required scenes come from the course `Project4.zip` (Re10k-1 indoor,
Waymo-405841 road, Dl3dv-2 garden); Truck comes from Tanks and Temples
(`tandt_db.zip`). Splits freeze held-out test frames and sample sparse training
frames on the original frame numbering.

Run the examples from the repository root in Bash. Place the original course
archive at `data/Project4.zip`, or set `CV4_PROJECT4_ZIP` to its absolute
path. Use new output directory names when repeating a preparation or run.

```bash
repo_root="$(pwd)"
run_root="$repo_root/runs"
course_archive="${CV4_PROJECT4_ZIP:-$repo_root/data/Project4.zip}"
mkdir -p "$run_root/deps"

# Outdoor splits. The wrapper takes the scene and output path; the archive
# path is passed in CV4_PROJECT4_ZIP.
for scene in Waymo-405841 Dl3dv-2; do
  CV4_PROJECT4_ZIP="$course_archive" bash scripts/part1_outdoor_job.sh \
    "$scene" "$run_root/part1_${scene}_64_v2"
  CV4_PROJECT4_ZIP="$course_archive" bash scripts/part1_outdoor_job.sh \
    "$scene" "$run_root/part2_${scene}_split_v1" --part2
done
```

For Re10k-1, the indoor helper checks the original 35 held-out frame names
against the early inspection split. The first command reconstructs that
inspection list from the course frame numbering. The final Part 1 and
Part 2 scripts then remove RGB duplicates and create their own splits.

```bash
phase1_split="$run_root/re10k_inspection_split.json"
python - "$phase1_split" <<'PY'
import json
import sys
from pathlib import Path

frames = [f"{i:05d}.png" for i in range(279)]
holdout = frames[::8]
eligible = [name for i, name in enumerate(frames) if i % 8 != 0]
training = [eligible[round(i * (len(eligible) - 1) / 63)] for i in range(64)]
with Path(sys.argv[1]).open("x", encoding="utf-8") as stream:
    json.dump({"train_images": training, "test_images": holdout}, stream)
PY

indoor_source="$run_root/re10k_prepared"
python phase2_helpers/prepare_re10k_phase2.py \
  "$course_archive" "$phase1_split" "$indoor_source"
python scripts/part1_re10k_split.py "$indoor_source" "$run_root/part1_re10k64_v2" --count 64
python scripts/part2_re10k_split.py "$indoor_source" "$run_root/part2_Re10k-1_split_v1"
```

For Truck, pass the extracted scene directory (containing `images/` and
`sparse/0/`) and the new output directory `runs/part2_TnT-truck_split_v1`
to `scripts/part3_truck_split.py`. Frozen protocol hashes live in
`provenance/` and `truck_protocol/`.

## 4. Running the experiments

The examples use `run_root="$PWD/runs"` from the repository root. The
launchers that validate output paths require absolute paths inside this
directory. Create the parent `runs/` directory before launching and let each
script create its own run directory. The examples assume the splits,
environments and weights are ready, including the LPIPS trunk at
`runs/deps/vgg16_features.pt` for scored runs. Use a GPU compute node for
reconstruction and scoring (`jsub` on the course HPC).

### Part 1 — four initializers, 64 views

```bash
run_root="$PWD/runs"
split="$run_root/part1_re10k64_v2"
colmap="$run_root/part1_re10k64_colmap_repro"

# Classical COLMAP initialization, then the shared 2,000-update optimization.
bash scripts/part1_colmap_job.sh "$split" "$colmap"
bash scripts/part1_3dgs_job.sh "$colmap" "$split" "$run_root/part1_re10k64_colmap_3dgs_repro"

# Feed-forward initializer (vggt | vggt-omega | da3-base).
bash scripts/verify_public_vggt.sh "$run_root/deps/vggt-1b.pt"
bash scripts/part1_feedforward_job.sh vggt "$run_root/deps/vggt-1b.pt" \
  "$split" "$run_root/part1_re10k64_vggt_repro" "$run_root/part1_re10k64_vggt_3dgs_repro" 420

# VGGT-Ω 416 reproduce weights and one scene. Choose a fresh tag for a rerun.
bash scripts/download_omega416.sh
bash scripts/run_omega416.sh Re10k-1 repro
```

For a custom set of scored runs, call `scripts/part1_report.py` with a new
result directory followed by the run directories to summarize.
`scripts/report_omega416.sh` is the historical four-method wrapper and
expects all 12 scored runs under its recorded names.

### Part 2 — unposed streaming reconstruction

```bash
run_root="$PWD/runs"
split="$run_root/part2_Re10k-1_split_v1"
for mode in full sparse; do
  bash scripts/part2_job.sh "$split" "$mode" "$run_root/part2_re10k_${mode}_repro"
done
```

The launcher scores the standard full and sparse runs. The separate indoor
equal-budget diagnostic uses `scripts/part2_re10k_budget_job.sh`.

### Part 3 — generated evidence and cross-view insertion

The fixed-topology GeoQuery runner expects the staged checkpoint,
SD-Turbo files and GeoQuery source under `runs/deps/geoquery/`. The paper
run uses `frozen`, which checks `split.json` and `cameras.json` against
the hashes in [the frozen protocol](provenance/part3_geoquery_frozen.json).
Use the original manifests for this mode. The split generators record
absolute source paths, so regenerating a manifest on a different machine may
change its hash even if the frame lists match. For a smoke run with a freshly
prepared split, use `pilot` and a fresh output directory.

```bash
run_root="$PWD/runs"
base="$run_root/part3_re10k_base_repro"
bash scripts/part3_sparse_base_job.sh Re10k-1 "$base" none

# With the original frozen split files in runs/part2_Re10k-1_split_v1:
bash scripts/part3_geoquery_job.sh Re10k-1 "$base/sparse/continued" \
  "$run_root/part3_re10k_geoquery_repro" frozen
```

The Truck wrapper takes two new absolute paths inside `runs/`. It also
checks for the scored outputs of the three required scenes under
`runs/part3_<scene>_final_20261114/`, so it expects the original run layout.

#### Course HPC extension launchers

With the auxiliary directories, environments and prior checkpoints staged
as described below, run the insertion experiment before the multi-seed
recheck. Set `AIAA3201_HPC_ROOT` to the parent of the staged directories
if it differs from the course default. The recheck reads the Garden
priors and first seed pair from the completed geometry run
(`aiaa3201_phase3_geometry_20261117/runs/final_v1/`).

```bash
bash phase3_geometry/run_geometry.sh final
bash phase3_recheck/launch.sh
```

Reports: `scripts/part1_report.py`, `scripts/part2_report.py`,
`scripts/part3_geoquery_report.py`, `scripts/part3_geometry_check.py`.

### Configurable paths

The core scripts resolve their checkout automatically. The historical
launchers and frozen protocols have the additional layout requirements below.

- **Core scripts** (`scripts/`) resolve the repository root automatically as the
  parent of `scripts/`. The shared environment `baseline/teammate/runtime_env.sh`
  defaults to that root and can be overridden before sourcing:
  `CV4_ROOT` (repo root), `CV4_BASE` (auxiliary env root), `CV4_ENV`
  (`$CV4_ROOT/envs/i3dgs`), `CV4_COMPILER` (`$CV4_BASE/envs/gcc11`), and
  `CV4_CUDA_MODULE` (default `cuda-11.8`; set empty to skip the module load on
  machines without an environment-module system). When the pinned compiler
  prefix is absent the system `gcc`/`g++` is used.
- **Part 1** env/data overrides: `CV4_3DGS_ENV` (the `geometry_mm`
  Python env, default `$CV4_PROJECT/envs/geometry_mm`) and `CV4_PROJECT4_ZIP`
  (default `$CV4_PROJECT/data/Project4.zip`).
- **Auxiliary launchers** (`phase1_trial/`, `phase2_helpers/`, `phase3_explore/`,
  `phase3_geometry/`, `phase3_recheck/`, `video_preview/`, `truck_protocol/`)
  were run on the course cluster and keep the original HPC *directory names*
  hard-coded (only the home prefix was parameterized). For example
  `phase2_helpers/runtime_env.sh` builds
  `${AIAA3201_HPC_ROOT:-/hpc/home/aiaa3201_001}/aiaa3201_phase2`, so overriding
  `AIAA3201_HPC_ROOT=/mnt/data` yields `/mnt/data/aiaa3201_phase2` rather than
  pointing inside this repo. These scripts do not affect any number, seed or
  result; they are the cluster submission wrappers. To reproduce one end-to-end,
  either (a) mirror the same subdirectory names under a new root and set
  `AIAA3201_HPC_ROOT` to it, or (b) edit the launcher's subdirectory paths to
  your layout. The expected top-level names are `aiaa3201_phase1`,
  `aiaa3201_phase2`, `aiaa3201_phase3_explore_20261117`,
  `aiaa3201_phase3_geometry_20261117`, `aiaa3201_phase3_geometry_recheck_20261118`,
  and `xingjian/project4`.
- `baseline/teammate/smoke_driver.py` and `evaluate_run.py` are **templates**:
  `scripts/part2_train.py` and `scripts/evaluate_existing.sh` rewrite their root
  to the repository root (`CV4_ROOT`) at run time, so the Part 2 evaluation path
  is portable as-is. Likewise `truck_protocol/scripts/geometry_prior.py` and
  `eval_audited.py` keep the literal cluster root because
  `truck_protocol/wsl_equivalent.sh` rewrites that literal into the staged
  location during preflight; override `AIAA3201_HPC_ROOT` in the launcher
  instead of editing these two files.

## 5. Results

Selected held-out comparisons (insertion vs. depth-only control). Full tables,
per-image differences and curves are in the paper and the report scripts.

| Garden (Dl3dv-2) | Indoor (Re10k-1) |
|---|---|
| ![Garden main comparison](assets/results/Dl3dv-2_main_comparison.jpg) | ![Indoor main comparison](assets/results/Re10k-1_main_comparison.jpg) |

| Road (Waymo-405841) | Truck (TnT) |
|---|---|
| ![Road main comparison](assets/results/Waymo-405841_main_comparison.jpg) | ![Truck main comparison](assets/results/TnT-truck_main_comparison.jpg) |

Cross-view-supported Gaussian insertion (`seeding`):

![Seeding rule](assets/results/seeding.png)

Headline findings: VGGT-Ω leads the indoor scene and COLMAP leads the garden
under matched 64-view initialization; continuing a six-keyframe indoor map from
30 to 2,000 updates gains 2.19 dB without registering another image; on the
garden, insertion reduces mean LPIPS by 0.0133 (39 held-out views) and 0.0138
(24 extra views) across four paired seeds, and by 0.0022 on Truck in a single
paired run.

## 6. Visualization / video

`scripts/render_hkust_video.py`, `scripts/assemble_hkust_video.py`,
`scripts/build_progress_video.py` and `video_preview/` render the comparison
clips and presentation stills from the frozen result tables. The final
submission videos are continuous held-out comparisons and selected novel views.

## Notes

- `scripts/build_review_pdf.py` builds an internal Chinese review PDF from a
  report file that is **not** part of this clean release; it is optional and not
  needed to reproduce any experiment.
- Upstream projects retain their own licenses (i3dgs / gaussian-splatting /
  graphdecoviewer: Inria/MPII; VGGT / VGGT-Ω: Meta; Depth Anything 3 / V2:
  ByteDance/DepthAnything; MegaLoc: gmberton; GeoQuery: DIG-UESTC, MIT;
  SD-Turbo: Stability AI). This repository only adds the experiment glue code,
  frozen protocols and the two small local patches in `provenance/patches/`.
