from pathlib import Path
import csv,json,math,shutil
import os
from PIL import Image,ImageOps,ImageDraw
# Configurable HPC home root (AIAA3201_HPC_ROOT); defaults to the original cluster path.
_HPC_ROOT = os.environ.get('AIAA3201_HPC_ROOT', '/hpc/home/aiaa3201_001')
root=Path(_HPC_ROOT + '/aiaa3201_phase3_geometry_20261117')
orig=Path(_HPC_ROOT + '/xingjian/project4')
out=root/'results'; out.mkdir(exist_ok=True)
read=lambda p:json.loads(p.read_text())
rows=[]; views=[]; comparisons=[]; seeds=[]; count=0
for scene in ('Re10k-1','Waymo-405841','Dl3dv-2'):
    p=root/'runs/final_v1'/scene; d=out/scene; d.mkdir(exist_ok=True)
    split=read(orig/'runs'/f'part2_{scene}_split_v1/split.json')
    shutil.copy2(p/'priors/prior.json',d/'prior.json')
    scores={}
    for branch in ('plain','depth','seeded','generated'):
        for r in (1,2):
            stage=f'{branch}{r}'; where=p/stage
            s=read(where/'heldout.json'); scores[stage]=s
            assert [v['name'] for v in s['views']]==split['test']
            assert set(x.name for x in (where/'heldout').glob('*.png'))==set(split['test'])
            for v in s['views']:
                assert all(math.isfinite(v[k]) for k in ('psnr','ssim','lpips_vgg'))
                with Image.open(where/'heldout'/v['name']) as im:
                    im.load(); assert list(im.size)==split['image_size'] and im.mode=='RGB'
                count+=1
            assert all(abs(sum(v[k] for v in s['views'])/len(s['views'])-s['means'][k])<1e-8 for k in ('psnr','ssim','lpips_vgg'))
            rows.append({'scene':scene,'stage':stage,**s['means']})
            views.extend({'scene':scene,'stage':stage,**v} for v in s['views'])
            for file in ('fit.json','heldout.json','projection_audit.json'):
                shutil.copy2(where/file,d/f'{stage}_{file}')
            if branch in ('seeded','generated'):
                seed=read(p/f'{branch}_seed{r}/seeding.json'); seeds.append({'scene':scene,'branch':branch,'round':r,**seed})
        if branch=='generated':
            for r in (1,2): shutil.copy2(p/f'generated_generation{r}/generation.json',d/f'generation{r}.json')
    old=read(orig/'runs'/f'part3_{scene}_final_20261114/control2/heldout.json')
    rows.append({'scene':scene,'stage':'old_control2',**old['means']})
    for r in (1,2):
        for branch,control in (('depth','plain'),('seeded','depth'),('generated','seeded'),('generated','plain')):
            a=scores[f'{branch}{r}']; b=scores[f'{control}{r}']; paired={v['name']:v for v in b['views']}
            comparisons.append({'scene':scene,'stage':f'{branch}{r}','reference':f'{control}{r}',
                **{f'delta_{k}':a['means'][k]-b['means'][k] for k in ('psnr','ssim','lpips_vgg')},
                **{f'wins_{k}':sum((v[k]-paired[v['name']][k])*(1 if k!='lpips_vgg' else -1)>0 for v in a['views']) for k in ('psnr','ssim','lpips_vgg')}})
    names=split['test']; chosen=[names[0],names[len(names)//2],names[-1]]
    board=Image.new('RGB',(1500,840),'white'); draw=ImageDraw.Draw(board)
    for col,label in enumerate(('Reference','Plain','Depth','Seeded','Generated')): draw.text((col*300+5,8),label,fill='black')
    for j,name in enumerate(chosen):
        files=[orig/'runs'/f'part2_{scene}_split_v1/test'/name]+[p/f'{b}2/heldout'/name for b in ('plain','depth','seeded','generated')]
        for col,file in enumerate(files):
            im=ImageOps.contain(Image.open(file).convert('RGB'),(294,240)); board.paste(im,(col*300,j*270+35));draw.text((col*300+3,j*270+267),name,fill='black')
    board.save(out/f'{scene}_comparison.jpg',quality=94)
def table(name,data):
    keys=list(dict.fromkeys(k for row in data for k in row))
    with (out/name).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=keys);writer.writeheader();writer.writerows(data)
table('scores.csv',rows);table('per_view.csv',views);table('comparisons.csv',comparisons);table('seeding.csv',seeds)
assert count==792
(out/'summary.json').write_text(json.dumps({'scores':rows,'comparisons':comparisons,'seeding':seeds},indent=2))
(out/'validation.json').write_text(json.dumps({'passed':True,'models':24,'renders':count,'checks':['PNG decode RGB size names','finite metrics','means checked']},indent=2))
print('GEOMETRY_SUMMARY_READY',count,flush=True)
