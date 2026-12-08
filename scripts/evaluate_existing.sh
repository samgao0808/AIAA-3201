#!/usr/bin/env bash
set -eo pipefail
PERSONAL_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
MODEL_SOURCE=${1:?Provide the absolute source model directory}
RUN=${2:?Provide a new absolute run directory under project4/runs}
[[ "$RUN" == "$PERSONAL_ROOT/runs/"* && "${RUN#"$PERSONAL_ROOT/runs/"}" != */* ]]
mkdir "$RUN"
source "$PERSONAL_ROOT/baseline/teammate/runtime_env.sh"
export CV4_ROOT="$PERSONAL_ROOT"
export TORCH_HOME="$PERSONAL_ROOT/runs/deps/torch"
export HF_HOME="$RUN/huggingface"
export TORCH_EXTENSIONS_DIR="$RUN/torch_extensions"
export CUPY_CACHE_DIR="$RUN/cupy"
export PYTHONDONTWRITEBYTECODE=1
export CV4_LPIPS_TRUNK="$PERSONAL_ROOT/runs/deps/vgg16_features.pt"
test -s "$CV4_LPIPS_TRUNK"
cp "$MODEL_SOURCE/metadata.json" "$MODEL_SOURCE/hierarchy.ply" "$RUN/"
cp "$PERSONAL_ROOT/baseline/teammate/eval_geometry.py" "$RUN/"
python - "$PERSONAL_ROOT/baseline/teammate/evaluate_run.py" "$RUN/evaluate_run.py" <<'PY'
from pathlib import Path
import sys
text = Path(sys.argv[1]).read_text()
old = "root = Path('/hpc/home/aiaa3201_001/aiaa3201_phase2')"
assert text.count(old) == 1
text = text.replace(old, "root = Path(os.environ['CV4_ROOT'])")
old = "perceptual = lpips.LPIPS(net='vgg').cuda().eval()"
assert text.count(old) == 1
text = text.replace(old, """from io import BytesIO
perceptual = lpips.LPIPS(net='vgg', pnet_rand=True)
trunk = torch.load(BytesIO(Path(os.environ['CV4_LPIPS_TRUNK']).read_bytes()),
                   map_location='cpu', weights_only=True)
perceptual.net.load_state_dict(trunk, strict=True)
perceptual = perceptual.cuda().eval()""")
Path(sys.argv[2]).write_text(text)
PY
printf 'MODEL_SOURCE=%s\nOUTPUT=%s\n' "$MODEL_SOURCE" "$RUN"
date -Is
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv
python -u "$RUN/evaluate_run.py" "$RUN"
date -Is
