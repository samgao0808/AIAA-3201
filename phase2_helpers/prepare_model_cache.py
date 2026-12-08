"""Populate the canonical Hugging Face cache from hash-verified downloads."""
import json
import os
from pathlib import Path

# Configurable HPC home root (AIAA3201_HPC_ROOT); defaults to the original cluster path.
_HPC_ROOT = os.environ.get('AIAA3201_HPC_ROOT', '/hpc/home/aiaa3201_001')
root = Path(_HPC_ROOT + '/aiaa3201_phase2')
for item in json.loads((root / 'logs/model_manifest.json').read_text()):
    if 'revision' not in item:
        continue
    cache = root / 'cache/huggingface/hub' / ('models--' + item['repo'].replace('/', '--'))
    snapshot = cache / 'snapshots' / item['revision']
    snapshot.mkdir(parents=True, exist_ok=True)
    link = snapshot / item['file']
    if not link.exists():
        link.symlink_to(item['path'])
    refs = cache / 'refs'
    refs.mkdir(exist_ok=True)
    (refs / 'main').write_text(item['revision'])
print('HF_CACHE_READY')
