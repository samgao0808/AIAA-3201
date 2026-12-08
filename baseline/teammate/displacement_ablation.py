"""One predeclared change: use the existing relative displacement (about 7.24px)."""
import json
import os
from pathlib import Path
import runpy
import sys
from collections import Counter

# Configurable HPC home root (AIAA3201_HPC_ROOT); defaults to the original cluster path.
_HPC_ROOT = os.environ.get('AIAA3201_HPC_ROOT', '/hpc/home/aiaa3201_001')

os.environ.setdefault('PYTORCH_ALLOC_CONF','expandable_segments:True')
root=Path(_HPC_ROOT + '/aiaa3201_phase2')
os.chdir(root/'src/i3dgs')
sys.path.insert(0,str(root/'src/i3dgs'))
from train import ReconstructionTask

out=Path(sys.argv[sys.argv.index('-m')+1])
out.mkdir(parents=True,exist_ok=True)
diagnostics={'intervention':'Only replace max(25,relative_threshold) with relative_threshold',
             'baseline_run':'full_26980','bootstrap_events':[],'incremental_outcomes':{}}
original_init=ReconstructionTask.initialize_modules
original_bootstrap=ReconstructionTask._process_bootstrap_frame
original_incremental=ReconstructionTask.incremental_recons
counts=Counter()

def initialize(self):
    original_init(self)
    diagnostics['original_displacement_px']=float(self.min_displacement)
    self.min_displacement=self.args.min_displacement*(self.width**2+self.height**2)**0.5
    diagnostics['new_displacement_px']=float(self.min_displacement)
    print('DISPLACEMENT_ABLATION',json.dumps(diagnostics),flush=True)

def bootstrap(self,image,info,desc_kpts,vpr_feature,frameID,pbar):
    waiting=self._recon_bootstrap_keyframe_dicts is not None
    result=original_bootstrap(self,image,info,desc_kpts,vpr_feature,frameID,pbar)
    if waiting and self._recon_bootstrap_keyframe_dicts is None:
        event={'input_index_zero_based':frameID,'image_name':info['name'],
               'keyframes_after_bootstrap':len(self.scene_model.keyframes)}
        diagnostics['bootstrap_events'].append(event)
        print('BOOTSTRAP_COMPLETED',json.dumps(event),flush=True)
    return result

def incremental(self,*args,**kwargs):
    result=original_incremental(self,*args,**kwargs)
    counts['accepted' if result[0] else str(result[1])]+=1
    return result

ReconstructionTask.initialize_modules=initialize
ReconstructionTask._process_bootstrap_frame=bootstrap
ReconstructionTask.incremental_recons=incremental
try:
    runpy.run_path(str(root/'smoke_driver.py'),run_name='__main__')
    diagnostics['completed']=True
finally:
    diagnostics['incremental_outcomes']=dict(counts)
    (out/'displacement_diagnostics.json').write_text(json.dumps(diagnostics,indent=2)+'\n')
