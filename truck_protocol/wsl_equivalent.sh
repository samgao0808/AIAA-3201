#!/bin/bash
set -euo pipefail
dst="$HOME/cv-truck-20261125"
proj="$dst/project"
run="$proj/runs/truck_geometry_20261125"
split="$proj/runs/part2_TnT-truck_split_v1"
base="$proj/runs/part3_TnT-truck_base_20261114/sparse/continued"
py="$dst/env/bin/python3.12"
export LD_LIBRARY_PATH="$dst/env/lib:/usr/lib/wsl/lib"
export PATH="$dst/env/bin:$PATH"
export PYTHONPATH="$run/scripts:$proj/scripts:$proj/src/i3dgs"
export PYTHONUTF8=1 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1
export TORCH_HOME="$dst/cache/torch" HF_HOME="$dst/cache/hf" PART2_VGG_FEATURES="$proj/runs/deps/vgg16_features.pt"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MAX_JOBS=4
cd "$run"
case "${1:?preflight or formal}" in
  preflight)
    # Unquoted heredoc delimiter so AIAA3201_HPC_ROOT expands in the patcher below.
    "$py" - "$proj" <<PY
from pathlib import Path
import sys,torch
print("PyTorch",torch.__version__,"CUDA",torch.version.cuda,torch.cuda.get_device_name(),flush=True)
for name in ("geometry_prior.py","eval_audited.py"):
    p=Path("scripts")/name
    src=p.read_text()
    old="${AIAA3201_HPC_ROOT:-/hpc/home/aiaa3201_001}/xingjian/project4"
    if old in src:
        p.write_text(src.replace(old,sys.argv[1]))
    assert sys.argv[1] in p.read_text()
PY
    if [[ ! -s priors/priors.npz ]]; then "$py" scripts/geometry_prior.py priors "$split" "$base" priors; fi
    mkdir -p smoke
    "$py" scripts/train_geometry.py fit "$split" "$base" "$run/smoke/model" --arm replay --priors priors/priors.npz --depth-weight .05 --steps 20 --seed 2001
    "$py" - "$split" <<'PY'
from pathlib import Path
import sys,json
split=Path(sys.argv[1])
out=Path("smoke/train_only_split")
out.mkdir()
cfg=json.loads((split/"split.json").read_text())
cfg["test"]=cfg["sparse"][:2]
(out/"split.json").write_text(json.dumps(cfg))
(out/"cameras.json").symlink_to(split/"cameras.json")
(out/"test").symlink_to(split/"sparse/images")
(out/"sparse").symlink_to(split/"sparse")
PY
    "$py" scripts/eval_audited.py "$run/smoke/train_only_split" sparse "$run/smoke/model"
    ;;
  formal)
    test -s smoke/model/heldout.json
    mkdir base
    ln -s "$base/metadata.json" "$base/hierarchy.ply" base/
    for branch in depth seeded; do
      model=$base
      for round in 1 2; do
        if [[ $branch == seeded ]]; then
          "$py" scripts/geometry_prior.py seed "$split" "$model" "newpoints$round" --priors priors/priors.npz
          model="$run/newpoints$round"
        fi
        dest="$run/$branch$round"
        "$py" scripts/train_geometry.py fit "$split" "$model" "$dest" --arm replay --priors priors/priors.npz --depth-weight .05 --steps 500 --seed "$((2000+round))"
        model=$dest
      done
    done
    for stage in base depth1 depth2 seeded1 seeded2; do
      "$py" scripts/eval_audited.py "$split" sparse "$run/$stage"
    done
    ;;
esac
