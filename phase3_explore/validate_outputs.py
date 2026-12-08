from pathlib import Path
import json,math
import os
from PIL import Image
# Configurable HPC home root (AIAA3201_HPC_ROOT); defaults to the original cluster path.
_HPC_ROOT = os.environ.get('AIAA3201_HPC_ROOT', '/hpc/home/aiaa3201_001')
root=Path(_HPC_ROOT + '/aiaa3201_phase3_explore_20261117')
orig=Path(_HPC_ROOT + '/xingjian/project4')
read=lambda p:json.loads(p.read_text())
count=0; groups=[]
for name in ('Re10k-1','Waymo-405841','Dl3dv-2','TnT-truck'):
    split=read(orig/'runs'/f'part2_{name}_split_v1/split.json')
    for arm in ('replay','anchored','appearance'):
        for r in (1,2):
            p=root/'runs/final_v1'/name/f'{arm}{r}'
            score=read(p/'heldout.json')
            assert [v['name'] for v in score['views']]==split['test']
            assert set(x.name for x in (p/'heldout').glob('*.png'))==set(split['test'])
            for v in score['views']:
                assert all(math.isfinite(v[k]) for k in ('psnr','ssim','lpips_vgg'))
                with Image.open(p/'heldout'/v['name']) as im:
                    im.load(); assert list(im.size)==split['image_size'] and im.mode=='RGB'
                count+=1
            for metric in ('psnr','ssim','lpips_vgg'):
                assert abs(sum(v[metric] for v in score['views'])/len(score['views'])-score['means'][metric])<1e-8
            groups.append({'scene':name,'stage':f'{arm}{r}','count':len(score['views'])})
assert count==786
out=root/'results/validation.json'
out.write_text(json.dumps({'passed':True,'render_count':count,'models':len(groups),'checks':['PNG decoded','RGB and dimensions','frozen test list','finite metrics','means recomputed'],'groups':groups},indent=2))
print('VALIDATED',count,'renders',len(groups),'models')
