import csv,json,math,shutil
import os
from pathlib import Path
from PIL import Image, ImageDraw, ImageOps

# Configurable HPC home root (AIAA3201_HPC_ROOT); defaults to the original cluster path.
_HPC_ROOT = os.environ.get('AIAA3201_HPC_ROOT', '/hpc/home/aiaa3201_001')
root=Path(_HPC_ROOT + '/aiaa3201_phase3_explore_20261117')
orig=Path(_HPC_ROOT + '/xingjian/project4')
out=root/'results'; out.mkdir(exist_ok=True)
read=lambda p:json.loads(p.read_text())
rows=[]; views=[]; differences=[]
for scene in ('Re10k-1','Waymo-405841','Dl3dv-2','TnT-truck'):
    folder=root/'runs/final_v1'/scene
    target=out/scene; target.mkdir(exist_ok=True)
    scores={}
    old=orig/'runs'/f'part3_{scene}_final_20261114'
    for arm,where in [(a,old/a) for a in ('base','control1','control2','direct2','weighted2')]+[(f'{a}{r}',folder/f'{a}{r}') for a in ('replay','anchored','appearance') for r in (1,2)]:
        data=read(where/'heldout.json'); scores[arm]=data
        assert all(math.isfinite(x) for x in data['means'].values())
        rows.append({'scene':scene,'stage':arm,**data['means']})
        views.extend({'scene':scene,'stage':arm,**v} for v in data['views'])
        if where.parent==folder:
            shutil.copy2(where/'fit.json',target/f'{arm}_fit.json')
            shutil.copy2(where/'heldout.json',target/f'{arm}_heldout.json')
    for arm in ('anchored','appearance'):
        for r in (1,2):
            for reference in (f'replay{r}',f'control{r}'):
                a=scores[f'{arm}{r}']; b=scores[reference]
                paired={v['name']:v for v in b['views']}
                differences.append({'scene':scene,'stage':f'{arm}{r}','reference':reference,
                    **{f'delta_{k}':a['means'][k]-b['means'][k] for k in ('psnr','ssim','lpips_vgg')},
                    **{f'wins_{k}':sum((v[k]-paired[v['name']][k])*(1 if k!='lpips_vgg' else -1)>0 for v in a['views']) for k in ('psnr','ssim','lpips_vgg')}})
        shutil.copy2(folder/f'{arm}_generation2/generation.json',target/f'{arm}_generation2.json')
    # Predefined first/middle/last test positions; do not select by measured quality.
    names=[v['name'] for v in scores['replay2']['views']]
    selected=[names[0],names[len(names)//2],names[-1]]
    board=Image.new('RGB',(1500,3*270+30),'white'); draw=ImageDraw.Draw(board)
    columns=['Reference','Old real-only','Replay','Anchored','Appearance']
    for col,label in enumerate(columns): draw.text((col*300+5,7),label,fill='black')
    split=orig/'runs'/f'part2_{scene}_split_v1'
    for j,name in enumerate(selected):
        candidates=list((split/'test').rglob(name))
        assert len(candidates)==1,(scene,name,candidates)
        sources=[candidates[0],old/'control2/heldout'/name,folder/'replay2/heldout'/name,folder/'anchored2/heldout'/name,folder/'appearance2/heldout'/name]
        for col,file in enumerate(sources):
            im=Image.open(file).convert('RGB'); im=ImageOps.contain(im,(294,240))
            board.paste(im,(col*300,j*270+35)); draw.text((col*300+3,j*270+278-10),name,fill='black')
    board.save(out/f'{scene}_comparison.jpg',quality=94)
def table(name,data):
    keys=list(dict.fromkeys(k for row in data for k in row))
    with (out/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys); w.writeheader(); w.writerows(data)
table('scores.csv',rows); table('per_view.csv',views); table('differences.csv',differences)
(out/'summary.json').write_text(json.dumps({'scores':rows,'comparisons':differences,'new_render_count':sum(len(read(root/'runs/final_v1'/s/f'{a}{r}'/'heldout.json')['views']) for s in ('Re10k-1','Waymo-405841','Dl3dv-2','TnT-truck') for a in ('replay','anchored','appearance') for r in (1,2))},indent=2))
print('SUMMARY_COMPLETE',out)
