"""Run the unmodified reconstruction task, then inspect and render its result."""
import json
import os
from pathlib import Path
import random
import socket
import sys
import threading
import time

import numpy as np
import torch
from PIL import Image
from plyfile import PlyData

# Configurable HPC home root (AIAA3201_HPC_ROOT); defaults to the original cluster path.
_HPC_ROOT = os.environ.get('AIAA3201_HPC_ROOT', '/hpc/home/aiaa3201_001')
root = Path(_HPC_ROOT + '/aiaa3201_phase2')
os.chdir(root / 'src/i3dgs')
sys.path.insert(0, str(root / 'src/i3dgs'))
socket.setdefaulttimeout(20)
from train import ReconstructionTask
from args import get_args
from scene.scene_model_evaluation import EvaluationMixin

# Upstream save() requests LPIPS even with no test views. Avoid loading an
# unused VGG checkpoint; the evaluation loop still returns no test metrics.
original_lpips = EvaluationMixin._ensure_lpips
def load_lpips_only_for_test_views(self):
    if any(k.info['is_test'] for k in self.keyframes):
        original_lpips(self)
EvaluationMixin._ensure_lpips = load_lpips_only_for_test_views
thread_errors = []
original_thread_hook = threading.excepthook
def record_thread_error(error):
    thread_errors.append(f'{error.exc_type.__name__}: {error.exc_value}')
    original_thread_hook(error)
threading.excepthook = record_thread_error

torch.manual_seed(0)
torch.cuda.manual_seed(0)
np.random.seed(0)
random.seed(0)
args = get_args()
assert args.test_hold == -1 and not args.use_colmap_poses and not args.eval_poses
out = Path(args.model_path)
out.mkdir(parents=True, exist_ok=True)
(out / 'arguments.json').write_text(json.dumps(vars(args), indent=2)+'\n')
start = time.perf_counter()
task = ReconstructionTask(args)
task.run()
assert not thread_errors, f'Background optimizer failed: {thread_errors}'
elapsed = time.perf_counter() - start
scene = task.scene_model
assert len(scene.keyframes) >= 2, 'Insufficient registered keyframes'
assert scene.n_active_gaussians > 0, 'No reconstructed Gaussians'
assert torch.isfinite(scene.xyz).all(), 'Non-finite Gaussian positions'
assert (out / 'hierarchy.ply').stat().st_size > 1000
assert (out / 'metadata.json').is_file()
poses = scene.get_Rts()
assert torch.isfinite(poses).all()
indices = sorted({0, len(scene.keyframes)//2, len(scene.keyframes)-1})
previews = []
with torch.no_grad():
    for idx in indices:
        frame = scene.keyframes[idx]
        rendered = scene.render_from_id(idx)['render'].detach().clamp(0,1)
        assert torch.isfinite(rendered).all()
        target = frame.image.cuda().squeeze(0)
        mse = (rendered-target).square().mean().item()
        stem = f'keyframe_{idx:03d}'
        for suffix, tensor in [('render', rendered), ('input', target)]:
            array = (tensor.detach().cpu().permute(1,2,0).numpy().clip(0,1)*255).round().astype('uint8')
            Image.fromarray(array).save(out / f'{stem}_{suffix}.png')
        previews.append({'index':idx, 'original_name':frame.info['name'],
                         'training_view_psnr':-10*np.log10(max(mse,1e-12)),
                         'render':f'{stem}_render.png', 'input':f'{stem}_input.png'})
vertices = PlyData.read(str(out/'hierarchy.ply'))['vertex'].data
leaf_mask = vertices['child_0'] < 0 if 'child_0' in vertices.dtype.names else np.ones(len(vertices),dtype=bool)
leaf_ids = np.flatnonzero(leaf_mask)
sample_ids = np.random.default_rng(0).choice(leaf_ids,min(20000,len(leaf_ids)),replace=False)
sample_xyz = np.stack([vertices[k][sample_ids] for k in ['x','y','z']],axis=-1)
sample_colors = np.stack([vertices[f'f_dc_{i}'][sample_ids] for i in range(3)],axis=-1)*0.28209479177387814+0.5
np.savez_compressed(out/'geometry_sample.npz',xyz=sample_xyz,colors=sample_colors.clip(0,1))
report = {'passed':True, 'input_images':len(task.dataset), 'registered_keyframes':len(scene.keyframes),
          'exported_hierarchy_nodes':len(vertices), 'exported_leaf_gaussians':len(leaf_ids),
          'active_gaussians':int(scene.n_active_gaussians), 'wall_seconds_including_initialization':elapsed,
          'torch_peak_allocated_gib':torch.cuda.max_memory_allocated()/1024**3,
          'gpu':torch.cuda.get_device_name(0), 'run':str(out), 'previews':previews,
          'scope':'Training-only reconstruction; preview PSNR is not heldout quality or final project result'}
(out / 'smoke_summary.json').write_text(json.dumps(report, indent=2)+'\n')
print(json.dumps(report, indent=2), flush=True)
