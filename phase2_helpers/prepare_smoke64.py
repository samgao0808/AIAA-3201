import hashlib
import json
import os
from pathlib import Path
import shutil

# Configurable HPC home root (AIAA3201_HPC_ROOT); defaults to the original cluster path.
_HPC_ROOT = os.environ.get('AIAA3201_HPC_ROOT', '/hpc/home/aiaa3201_001')
root = Path(_HPC_ROOT + '/aiaa3201_phase2')
data = root / 'data/re10k1'
pool = (data / 'manifests/full.txt').read_text().splitlines()
test = set((data / 'manifests/test.txt').read_text().splitlines())
selected = [pool[round(i * (len(pool)-1) / 63)] for i in range(64)]
assert len(set(selected)) == 64 and not (set(selected) & test)
dest = root / 'data/smoke64'
(dest / 'images').mkdir(parents=True, exist_ok=True)
for name in selected:
    source = data / 'full/images' / name
    target = dest / 'images' / name
    if target.exists():
        assert target.read_bytes() == source.read_bytes()
    else:
        shutil.copy2(source, target)
assert len(list((dest / 'images').iterdir())) == 64
assert set(p.name for p in dest.iterdir()) == {'images'}
report = {'source': str(data / 'full/images'), 'destination': str(dest), 'count': 64,
          'selection': '64 evenly spaced indices in frozen 244-image training pool; round(i*243/63)',
          'names': selected, 'heldout_overlap': 0, 'poses_or_intrinsics_as_input': False,
          'sha256': {n: hashlib.sha256((dest/'images'/n).read_bytes()).hexdigest() for n in selected}}
(root / 'logs/smoke64_input.json').write_text(json.dumps(report, indent=2)+'\n')
print(json.dumps({k:v for k,v in report.items() if k != 'sha256'}, indent=2))
