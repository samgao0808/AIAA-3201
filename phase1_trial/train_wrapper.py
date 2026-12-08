"""Run the unchanged official training entry point and record GPU memory/time."""
import json
import os
from pathlib import Path
import runpy
import sys
import time

import torch

model = Path(sys.argv[sys.argv.index('-m') + 1])
source = Path(__file__).resolve().parent / 'gaussian-splatting'
if not (source / 'train.py').is_file():
    raise RuntimeError(f'Official training entry point missing: {source}')
# runpy.run_path does not add the script's parent to sys.path as direct execution does.
os.chdir(source)
sys.path.insert(0, str(source))
torch.cuda.reset_peak_memory_stats()
torch.cuda.synchronize()
started = time.perf_counter()
sys.argv[0] = str(source / 'train.py')
runpy.run_path(str(source / 'train.py'), run_name='__main__')
torch.cuda.synchronize()
result = {
    'gpu': torch.cuda.get_device_name(0),
    'torch': torch.__version__, 'cuda_build': torch.version.cuda,
    'train_wall_seconds': time.perf_counter() - started,
    'peak_allocated_GiB': torch.cuda.max_memory_allocated() / 2**30,
    'peak_reserved_GiB': torch.cuda.max_memory_reserved() / 2**30,
    'memory_scope': 'PyTorch allocator during training; excludes CUDA context and extension compilation',
}
(model / 'train_runtime.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
print('TRAIN_RUNTIME:', json.dumps(result, indent=2), flush=True)
