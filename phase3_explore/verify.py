from pathlib import Path
import json,sys,math
p=Path(sys.argv[1]); steps=int(sys.argv[2]); records=[]
for scene in [x for x in p.iterdir() if (x/'replay1').is_dir()]:
    primary={}
    for arm in ('replay','anchored','appearance'):
        for r in (1,2):
            fit=json.loads((scene/f'{arm}{r}'/'fit.json').read_text())
            assert sum(fit['draws']['real'].values())==steps
            assert fit['auxiliary_count']==steps*3//10
            assert all(math.isfinite(v) for key in ('train_before','train_after') for v in fit[key].values())
            assert max(fit['mean_absolute_xyz_change'],fit['mean_absolute_dc_change'])>0
            if r in primary: assert primary[r]==fit['draws']['real']
            primary[r]=fit['draws']['real']
            records.append({'scene':scene.name,'arm':arm,'round':r,'train_before':fit['train_before'],'train_after':fit['train_after']})
        if arm!='replay':
            g=json.loads((scene/f'{arm}_generation2'/'generation.json').read_text())
            assert all(v['mean_abs_rgb_change']>0 for v in g['views'])
(p/'passed.json').write_text(json.dumps({'success':True,'records':records,'holdout_evaluated':steps==500},indent=2))
print('ALL_CHECKS_PASSED',p,flush=True)