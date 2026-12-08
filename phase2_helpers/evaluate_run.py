"""Evaluate a completed model on 35 frozen, previously unseen views."""
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

# Configurable HPC home root (AIAA3201_HPC_ROOT); defaults to the original cluster path.
_HPC_ROOT = os.environ.get('AIAA3201_HPC_ROOT', '/hpc/home/aiaa3201_001')
root = Path(_HPC_ROOT + '/aiaa3201_phase2')
run = Path(sys.argv[1])
sys.path.insert(0,str(root/'src/i3dgs'))
os.chdir(root/'src/i3dgs')
from eval_geometry import align_sim3, reference_c2w, reference_to_model_w2c
from args import get_args
from scene.scene_model import SceneModel
from fused_ssim import fused_ssim
from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer
import lpips

metadata = json.loads((run/'metadata.json').read_text())
reference = {r['image_name']:r for r in json.loads((root/'data/re10k1/reference/cameras.json').read_text())}
frames = metadata['keyframes']
names = [f['info']['name'] for f in frames]
assert len(set(names)) == len(names) and all(n in reference for n in names)
test_names = (root/'data/re10k1/manifests/test.txt').read_text().splitlines()
assert not set(names)&set(test_names)
estimated_c2w = np.linalg.inv(np.array([f['Rt'] for f in frames]))
gt_c2w = np.array([reference_c2w(reference[n]) for n in names])
scale, rotation, translation, singular = align_sim3(estimated_c2w[:,:3,3],gt_c2w[:,:3,3])
aligned = scale*estimated_c2w[:,:3,3]@rotation.T+translation
errors = np.linalg.norm(aligned-gt_c2w[:,:3,3],axis=1)
pose_report = {'convention':'course JSON c2w, quaternion xyzw; audited against independent COLMAP',
    'alignment':'positive-scale Umeyama Sim3 fitted only on registered training keyframes',
    'matched_training_keyframes':len(names), 'ate_rmse_reference_units':float(np.sqrt(np.mean(errors**2))),
    'ate_median_reference_units':float(np.median(errors)), 'scale_model_to_reference':float(scale),
    'rotation_model_to_reference':rotation.tolist(), 'translation_model_to_reference':translation.tolist(),
    'alignment_covariance_singular_values':singular.tolist(),
    'trajectory':[{'name':n,'estimated_aligned':p.tolist(),'reference':g.tolist(),'error':float(e)}
                  for n,p,g,e in zip(names,aligned,gt_c2w[:,:3,3],errors)]}
(run/'pose_evaluation.json').write_text(json.dumps(pose_report,indent=2)+'\n')

sys.argv = ['evaluate_run.py','-s',str(root/'data/re10k1/full'),'--viewer_mode','none']
args = get_args()
scene = SceneModel.from_scene(str(run),args)
perceptual = lpips.LPIPS(net='vgg').cuda().eval()
output = run/'heldout'
output.mkdir(exist_ok=True)
rows = []

def render_exact(view, fx, fy, cx, cy):
    """Use the same hierarchy and rasterizer, with the exact evaluation K."""
    centre = -(view[:3,:3] @ view[3,:3])
    scene.hierarchy.update_cut(centre,scene.render_tau)
    projection = torch.zeros((4,4),device='cuda')
    projection[0,0],projection[1,1] = 2*fx/256,2*fy/256
    projection[0,2],projection[1,2] = (2*cx+1)/256-1,(2*cy+1)/256-1
    near,far = args.render_near_plane,args.render_far_plane
    projection[2,2],projection[2,3],projection[3,2] = far/(far-near),-far*near/(far-near),1
    with scene.lock:
        values = scene._prepare_render_params(False,1.0)
        if values is None:
            return torch.zeros(3,256,256,device='cuda')
        xyz,opacity,dc,rest,logscale,rotation = values
        settings = GaussianRasterizationSettings(256,256,256/(2*fx),256/(2*fy),
            torch.zeros(3,device='cuda'),1.0,projection.T.contiguous(),scene.active_sh_degree,centre,False,False)
        image,_,_,_ = GaussianRasterizer(settings)(xyz,torch.zeros_like(xyz),torch.sigmoid(opacity),
            dc,rest,torch.exp(logscale),F.normalize(rotation,dim=-1),view)
        return image

torch.cuda.reset_peak_memory_stats()
start = time.perf_counter()
with torch.no_grad():
    # Match the stock renderer at its default intrinsics before using exact K.
    view = scene.keyframes[0].get_Rt().T.contiguous()
    baseline = scene.render(256,256,view,1.0,torch.zeros(3,device='cuda'))['render']
    exact = render_exact(view,float(scene.f),float(scene.f),127.5,127.5)
    calibration_delta = float((baseline-exact).abs().max())
    assert calibration_delta < 1e-4, f'Projection convention mismatch: {calibration_delta}'
    for name in test_names:
        ref = reference[name]
        pose = reference_to_model_w2c(reference_c2w(ref),scale,rotation,translation)
        view = torch.tensor(pose.T.copy(),device='cuda',dtype=torch.float32)
        prediction = render_exact(view,ref['fx']*256,ref['fy']*256,ref['cx']*256,ref['cy']*256).clamp(0,1)
        truth = torch.tensor(np.array(Image.open(root/'data/re10k1/test/images'/name)).copy(),device='cuda',dtype=torch.float32).permute(2,0,1)/255
        assert torch.isfinite(prediction).all()
        mse = torch.mean((prediction-truth)**2).item()
        row = {'name':name,'psnr':float(-10*np.log10(max(mse,1e-12))),
               'ssim':float(fused_ssim(prediction[None],truth[None],train=False).item()),
               'lpips_vgg':float(perceptual(prediction[None]*2-1,truth[None]*2-1).item()),
               'black_pixel_fraction':float((prediction.max(dim=0).values<0.01).float().mean())}
        Image.fromarray((prediction.cpu().permute(1,2,0).numpy()*255).round().astype('uint8')).save(output/name)
        rows.append(row)
        print(json.dumps(row),flush=True)
summary = {'test_images':len(rows),'protocol':'35 frozen heldout images, no test-pose refinement or exposure fitting; RGB [0,1], black background; LPIPS-VGG [-1,1]',
    'intrinsics':'exact normalized course fx/fy/cx/cy times 256, via explicit projection matrix',
    'stock_projection_equivalence_max_abs_delta':calibration_delta,
    'means':{k:float(np.mean([r[k] for r in rows])) for k in ['psnr','ssim','lpips_vgg','black_pixel_fraction']},
    'ate_rmse_reference_units':pose_report['ate_rmse_reference_units'],'registered_training_keyframes':len(names),
    'eval_seconds':time.perf_counter()-start, 'views':rows}
(run/'heldout_evaluation.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary['means']),flush=True)
