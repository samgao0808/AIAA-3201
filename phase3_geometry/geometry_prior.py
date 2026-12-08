"""Training-only relative inverse-depth priors and cross-view-supported Gaussian insertion."""
import argparse,json,sys
import os
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
import torch
import torch.nn.functional as F
import anchor_reference as ref

# Configurable HPC home root (AIAA3201_HPC_ROOT); defaults to the original cluster path.
_HPC_ROOT = os.environ.get('AIAA3201_HPC_ROOT', '/hpc/home/aiaa3201_001')
ORIG=Path(_HPC_ROOT + '/xingjian/project4')
read=lambda p:json.loads(Path(p).read_text())

def correlation_loss(prediction,target,mask):
    x=prediction[mask]; y=target[mask]
    if len(x)<64: return prediction.sum()*0
    x=x-x.mean(); y=y-y.mean()
    return 1-(x*y).sum()/torch.sqrt(x.square().sum()*y.square().sum()).clamp_min(1e-8)

@torch.no_grad()
def priors(args):
    scene,_,_,poses,_=ref.scene_for(args)
    sys.path.insert(0,str(ORIG/'src/i3dgs/submodules/Depth-Anything-V2'))
    from depth_anything_v2.dpt import DepthAnythingV2
    model=DepthAnythingV2(encoder='vits',features=64,out_channels=[48,96,192,384])
    model.load_state_dict(torch.load(ORIG/'src/i3dgs/models/depth_anything_v2_vits.pth',map_location='cpu',weights_only=True),strict=True)
    model=model.cuda().eval()
    args.output.mkdir()
    arrays={}; rows=[]
    for name,pose in poses.items():
        rgb=np.asarray(Image.open(args.split/'sparse/images'/name).convert('RGB'))
        raw=model.infer_image(rgb[:,:,::-1].copy(),input_size=518)
        mono=torch.tensor(raw,device='cuda',dtype=torch.float32)
        _,depth,alpha=ref.scene_depth(scene,pose)
        valid=(alpha>.9)&(depth>0)&torch.isfinite(mono)
        assert valid.sum()>128
        x=mono[valid]; y=depth[valid].reciprocal()
        design=torch.stack([x,torch.ones_like(x)],1)
        keep=torch.ones_like(x,dtype=torch.bool)
        for _ in range(3):
            coeff=torch.linalg.lstsq(design[keep],y[keep,None]).solution[:,0]
            residual=(design@coeff-y).abs()
            keep=residual<torch.quantile(residual,.8).clamp_min(1e-7)
        assert coeff[0]>0 and torch.isfinite(coeff).all(), (name,coeff)
        aligned=mono*coeff[0]+coeff[1]
        arrays[name]=aligned.cpu().numpy()
        arrays[name+'__mask']=valid.cpu().numpy()
        rows.append({'name':name,'scale':coeff[0].item(),'offset':coeff[1].item(),
                     'fit_pixels':int(valid.sum()),'training_correlation':float(1-correlation_loss(mono,depth.clamp_min(1e-8).reciprocal(),valid)),
                     'positive_fraction':float((aligned>0).float().mean())})
    np.savez_compressed(args.output/'priors.npz',**arrays)
    (args.output/'prior.json').write_text(json.dumps({'registered_training_only':list(poses),'rows':rows,'reference_cameras_used':False,'source':str(args.source)},indent=2))
    print('PRIORS_READY',rows,flush=True)

def sample(image,u,v):
    h,w=image.shape[-2:]
    grid=torch.stack([2*u/(w-1)-1,2*v/(h-1)-1],-1)[None,None]
    return F.grid_sample(image[None],grid,align_corners=True).squeeze(0).squeeze(1).T

@torch.no_grad()
def seed(args):
    scene,_,metadata,poses,_=ref.scene_for(args)
    h=scene.hierarchy; n=h.active_gaussians_count
    cache=np.load(args.priors)
    names=list(poses); focal=scene.f.item(); W,H=scene.width,scene.height
    rgbs={name:ref.load_image(args.split/'sparse/images'/name) for name in names}
    invs={name:torch.tensor(cache[name],device='cuda') for name in names}
    candidates=[]; total_candidates=0
    yy,xx=torch.meshgrid(torch.arange(2,H,4,device='cuda'),torch.arange(2,W,4,device='cuda'),indexing='ij')
    yy,xx=yy.flatten(),xx.flatten()
    for k,name in enumerate(names):
        rgb=rgbs[name]; inv=invs[name][yy,xx]
        good=(inv>1e-6)&torch.isfinite(inv)
        x,y=xx[good],yy[good]; z=inv[good].reciprocal()
        cam=torch.stack([(x-(W-1)/2)*z/focal,(y-(H-1)/2)*z/focal,z],1)
        pose=torch.tensor(poses[name],device='cuda',dtype=torch.float32)
        world=cam@pose[:3,:3].T+pose[:3,3]
        colors=rgb[:,y,x].T
        rendered,_,alpha=ref.scene_depth(scene,poses[name])
        priority=(rendered-rgb).abs().mean(0)[y,x]+.1*(1-alpha[y,x])
        support=torch.zeros(len(x),device='cuda',dtype=torch.int32)
        for other in names:
            if other==name: continue
            matrix=torch.tensor(np.linalg.inv(poses[other]),device='cuda',dtype=torch.float32)
            c=world@matrix[:3,:3].T+matrix[:3,3]
            u=focal*c[:,0]/c[:,2].clamp_min(1e-8)+(W-1)/2
            v=focal*c[:,1]/c[:,2].clamp_min(1e-8)+(H-1)/2
            valid=(c[:,2]>0)&(u>=0)&(u<W-1)&(v>=0)&(v<H-1)
            prior=sample(invs[other][None],u,v)[:,0]
            color=sample(rgbs[other],u,v)
            valid &= (prior>0)&((prior-c[:,2].clamp_min(1e-8).reciprocal()).abs()/(prior.abs()+1e-8)<.15)
            valid &= (colors-color).abs().mean(1)<.20
            support+=valid.int()
        keep=(support>=1)&(priority>=torch.quantile(priority,.6))
        total_candidates+=len(x)
        if keep.any():
            candidates.append((world[keep],colors[keep],z[keep]/focal,priority[keep],torch.full_like(z[keep],k,dtype=torch.int32)))
    args.output.mkdir()
    added=0; supported=0
    if candidates:
        xyz,rgb,foot,score,kid=[torch.cat([a[i] for a in candidates]).cpu().numpy() for i in range(5)]
        supported=len(xyz)
        dist,nearest=cKDTree(scene.xyz.cpu().numpy()).query(xyz,k=1)
        valid=(dist>.75*foot)&np.isfinite(dist)
        xyz,rgb,foot,score,kid,nearest=[a[valid] for a in (xyz,rgb,foot,score,kid,nearest)]
        if len(xyz):
            order=np.argsort(-score,kind='stable')
            voxel=max(float(np.median(foot))*2,1e-6)
            _,unique=np.unique(np.floor(xyz[order]/voxel).astype(np.int64),axis=0,return_index=True)
            selected=order[np.sort(unique)][:4096]; added=len(selected)
            indices=torch.tensor(nearest[selected],device='cuda',dtype=torch.long)
            new={k:v['val'][indices].clone() for k,v in h.active_gaussians.items()}
            new['xyz']=torch.tensor(xyz[selected],device='cuda')
            new['f_dc']=((torch.tensor(rgb[selected],device='cuda')-.5)/.28209479177387814)[:,None,:]
            new['f_rest'].zero_()
            new['opacity'].fill_(float(np.log(.05/.95)))
            new['scaling']=torch.log(torch.tensor(foot[selected],device='cuda').clamp_min(1e-6)*1.5)[:,None].repeat(1,3)
            new['rotation'].zero_(); new['rotation'][:,0]=1
            new['id_in_hierarchy'].fill_(-1); new['parent'].fill_(-1); new['children'].fill_(-1)
            new['kf_id']=torch.tensor(kid[selected],device='cuda',dtype=torch.int32)
            h.add_and_prune(new,torch.ones(n,device='cuda',dtype=torch.bool))
    assert h.active_gaussians_count==n+added
    h.save_ply(str(args.output/'hierarchy.ply'))
    (args.output/'metadata.json').write_text(json.dumps(metadata,indent=2))
    log={'before':n,'added':added,'after':n+added,'candidates':total_candidates,'cross_view_supported':supported,'max_new':4096,'source':str(args.source)}
    (args.output/'seeding.json').write_text(json.dumps(log,indent=2)); print('SEEDING',log,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('stage',choices=['priors','seed']);p.add_argument('split',type=Path);p.add_argument('source',type=Path);p.add_argument('output',type=Path);p.add_argument('--priors',type=Path)
    a=p.parse_args(); priors(a) if a.stage=='priors' else seed(a)
