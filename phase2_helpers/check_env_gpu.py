"""Step 2 acceptance checks using synthetic tensors, with no scene reconstruction."""
import gc
import importlib
import json
import os
from pathlib import Path
import platform
import subprocess
import socket
import sys
import time
import traceback

import torch
import cupy as cp

# Configurable HPC home root (AIAA3201_HPC_ROOT); defaults to the original cluster path.
_HPC_ROOT = os.environ.get('AIAA3201_HPC_ROOT', '/hpc/home/aiaa3201_001')
ROOT = Path(_HPC_ROOT + '/aiaa3201_phase2')
SOURCE = ROOT / 'src/i3dgs'
os.chdir(SOURCE)
sys.path.insert(0, str(SOURCE))
torch.manual_seed(0)
socket.setdefaulttimeout(20)
torch.set_num_threads(4)
report = {'python': platform.python_version(), 'torch': torch.__version__,
          'cuda_build': torch.version.cuda, 'cupy': cp.__version__,
          'gpu': torch.cuda.get_device_name(0), 'gpu_bytes': torch.cuda.get_device_properties(0).total_memory,
          'checks': [], 'scope': 'environment only; synthetic inputs; no training/reconstruction/evaluation'}


def check(name, fn):
    print(f'CHECK {name}', flush=True)
    t0 = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    try:
        result = fn()
        torch.cuda.synchronize()
        record = {'name': name, 'passed': True, 'details': result,
                  'elapsed_seconds': time.perf_counter() - t0,
                  'torch_peak_allocated_bytes': torch.cuda.max_memory_allocated()}
    except Exception:
        record = {'name': name, 'passed': False, 'traceback': traceback.format_exc(),
                  'elapsed_seconds': time.perf_counter() - t0}
    report['checks'].append(record)
    (ROOT / 'logs/environment_check.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(record), flush=True)
    gc.collect()
    torch.cuda.empty_cache()


def cuda_check():
    assert torch.cuda.is_available() and torch.version.cuda == '11.8'
    a = cp.arange(1024, dtype=cp.float32)
    assert float((a * a).sum().get()) == 357389824.0
    kernel = cp.RawKernel('extern "C" __global__ void twice(float* x) { int i=blockIdx.x*blockDim.x+threadIdx.x; x[i]*=2; }', 'twice')
    kernel((4,), (256,), (a,))
    cp.cuda.get_current_stream().synchronize()
    assert float(a[10].get()) == 20.0
    return 'PyTorch CUDA and CuPy NVRTC kernel passed'


def extensions_check():
    for name in ('diff_gaussian_rasterization', 'simple_knn._C', 'fused_ssim'):
        importlib.import_module(name)
    from simple_knn._C import distCUDA2
    points = torch.randn(32, 3, device='cuda')
    distances = distCUDA2(points)
    assert torch.isfinite(distances).all() and (distances >= 0).all()
    from fused_ssim import fused_ssim
    image = torch.rand(1, 3, 32, 32, device='cuda', requires_grad=True)
    score = fused_ssim(image, image.detach().clone())
    score.backward()
    assert abs(score.item() - 1) < 1e-4 and torch.isfinite(image.grad).all()
    return {'native_imports': 3, 'knn_points': 32, 'ssim_identity': score.item(), 'ssim_backward': True}


def raster_check():
    from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer
    from utils import getProjectionMatrix
    projection = getProjectionMatrix(0.01, 100.0, 1.57079632679, 1.57079632679).T.cuda()
    settings = GaussianRasterizationSettings(32, 32, 1.0, 1.0, torch.zeros(3, device='cuda'),
                                             1.0, projection, 0, torch.zeros(3, device='cuda'), False, False)
    points = (torch.randn(16, 3, device='cuda') * 0.1 + torch.tensor([0, 0, 2], device='cuda')).requires_grad_()
    dc = torch.zeros(16, 1, 3, device='cuda', requires_grad=True)
    rest = torch.zeros(16, 15, 3, device='cuda', requires_grad=True)
    rotations = torch.tensor([[1., 0, 0, 0]], device='cuda').repeat(16, 1)
    image, _, _, radii = GaussianRasterizer(settings)(points, torch.zeros_like(points, requires_grad=True),
        torch.full((16, 1), 0.5, device='cuda'), dc, rest,
        torch.full((16, 3), 0.05, device='cuda'), rotations, torch.eye(4, device='cuda'))
    assert image.shape == (3, 32, 32) and torch.isfinite(image).all() and (radii > 0).any()
    image.sum().backward()
    assert torch.isfinite(points.grad).all() and torch.isfinite(dc.grad).all()
    return {'image_shape': list(image.shape), 'visible_gaussians': int((radii > 0).sum()), 'backward': True}


def jit_check():
    from poses.ransac import RANSACEstimator, EstimatorType
    from poses.triangulator import Triangulator
    objects = [RANSACEstimator(64, 2.0, kind) for kind in EstimatorType]
    objects.append(Triangulator(128, 2, 2.0))
    return 'Fundamental matrix, P3P and triangulation CUDA kernels compiled'


def entry_check():
    result = subprocess.run([sys.executable, 'train.py', '--help'], capture_output=True,
                            text=True, encoding='utf-8', errors='replace', timeout=120)
    (ROOT / 'logs/train_help.txt').write_text(result.stdout + result.stderr)
    assert result.returncode == 0, result.stderr
    assert '--viewer_mode' in result.stdout and '--da3_model_dir' in result.stdout
    return 'Full training entry point imports and argument parsing passed'


def xfeat_check():
    from scene.dense_extractor import DenseExtractor
    extractor = DenseExtractor(256, 256)
    features = extractor(torch.rand(3, 256, 256, device='cuda'))
    assert torch.isfinite(features).all()
    return {'shape': list(features.shape)}


def lighterglue_check():
    from poses.lighterglue_matcher import LightGlue
    # Weight loading and module creation; full matching belongs to step 3.
    weights = SOURCE / 'submodules/xfeat/weights/xfeat-lighterglue.pt'
    model = LightGlue(weights_path=str(weights)).cuda().eval()
    return {'parameters': sum(p.numel() for p in model.parameters())}


def vpr_check():
    from scene.vpr_model import VPRModelWrapper
    model = VPRModelWrapper(256, 256)
    descriptor = model(torch.rand(3, 256, 256, device='cuda'))
    assert torch.isfinite(descriptor).all()
    norms = descriptor.norm(dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=0.01)
    return {'shape': list(descriptor.shape), 'cuda_graph': model.use_cuda_graph,
            'descriptor_norms': norms.tolist()}


def depth_v2_check():
    from scene.mono_depth import MonoDepthEstimator
    model = MonoDepthEstimator(256, 256)
    depth, confidence = model(torch.rand(3, 256, 256, device='cuda'))
    assert torch.isfinite(depth).all() and torch.isfinite(confidence).all()
    return {'depth_shape': list(depth.shape), 'confidence_shape': list(confidence.shape),
            'cuda_graph': model.use_cuda_graph}


def depth_v3_check():
    from poses.depth_anything3 import DepthAnything3
    model = DepthAnything3(256, 256, 8, str(ROOT / 'models/DA3-BASE'))
    # Constructor runs the upstream 8-view synthetic warm-up.
    return {'model': 'DA3-BASE', 'warmup_views': 8, 'parameters': sum(p.numel() for p in model.model.parameters())}


for name, fn in [('cuda_and_cupy', cuda_check), ('native_extensions', extensions_check), ('gaussian_rasterizer', raster_check),
                 ('pose_cuda_jit', jit_check), ('train_entry', entry_check),
                 ('xfeat', xfeat_check), ('lighterglue', lighterglue_check),
                 ('megaloc', vpr_check), ('depth_anything_v2', depth_v2_check),
                 ('depth_anything_v3', depth_v3_check)]:
    check(name, fn)
report['passed'] = all(c['passed'] for c in report['checks'])
(ROOT / 'logs/environment_check.json').write_text(json.dumps(report, indent=2) + '\n')
print('ENVIRONMENT_CHECK_PASSED' if report['passed'] else 'ENVIRONMENT_CHECK_FAILED', flush=True)
sys.exit(0 if report['passed'] else 1)
