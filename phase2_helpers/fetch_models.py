"""Download public, pinned model snapshots on the HPC; never run reconstruction."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import urllib.request

# Configurable HPC home root (AIAA3201_HPC_ROOT); defaults to the original cluster path.
_HPC_ROOT = os.environ.get('AIAA3201_HPC_ROOT', '/hpc/home/aiaa3201_001')
ROOT = Path(_HPC_ROOT + '/aiaa3201_phase2')
SOURCES = ROOT / 'src'
ENDPOINTS = ('https://hf-mirror.com', 'https://huggingface.co')


def read_json(url):
    # Cluster curl uses the site network configuration more reliably than urllib.
    result = subprocess.run(['curl', '-fsSL', '--connect-timeout', '15', '--max-time', '40', url],
                            check=True, capture_output=True, text=True)
    return json.loads(result.stdout)


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def snapshot(repo, files, dest):
    errors = []
    for endpoint in ENDPOINTS:
        try:
            meta = read_json(f'{endpoint}/api/models/{repo}?blobs=true')
            break
        except Exception as error:
            errors.append(f'{endpoint}: {type(error).__name__}')
    else:
        raise RuntimeError(f'Model metadata unavailable: {repo}: {errors}')
    revision = meta['sha']
    siblings = {item['rfilename']: item for item in meta['siblings']}
    dest.mkdir(parents=True, exist_ok=True)
    output = []
    for filename in files:
        item = siblings[filename]
        expected = item.get('lfs', {}).get('sha256')
        target = dest / filename
        if not (target.is_file() and (not expected or sha256(target) == expected)):
            for candidate in (endpoint,) + tuple(e for e in ENDPOINTS if e != endpoint):
                print(f'Downloading {repo}/{filename} at {revision} via {candidate}', flush=True)
                temp = target.with_suffix(target.suffix + '.part')
                result = subprocess.run(['curl', '-fL', '--retry', '2', '--connect-timeout', '20',
                                         '--max-time', '900', '--speed-limit', '2048', '--speed-time', '60',
                                         '-o', str(temp), f'{candidate}/{repo}/resolve/{revision}/{filename}'])
                if result.returncode == 0 and (not expected or sha256(temp) == expected):
                    os.replace(temp, target)
                    break
            else:
                raise RuntimeError(f'Weight download/hash verification failed: {repo}/{filename}')
        record = {'repo': repo, 'revision': revision, 'file': filename, 'path': str(target),
                  'bytes': target.stat().st_size, 'sha256': sha256(target), 'expected_sha256': expected,
                  'metadata_endpoint': endpoint}
        output.append(record)
        print(json.dumps(record), flush=True)
    return output


def main():
    records = []
    models = ROOT / 'models'
    records += snapshot('depth-anything/DA3-BASE', ['config.json', 'model.safetensors'], models / 'DA3-BASE')
    records += snapshot('gberton/MegaLoc', ['config.json', 'model.safetensors'], models / 'MegaLoc')
    records += snapshot('depth-anything/Depth-Anything-V2-Small', ['depth_anything_v2_vits.pth'], SOURCES / 'i3dgs' / 'models')
    for filename in ('xfeat.pt', 'xfeat-lighterglue.pt'):
        path = SOURCES / 'i3dgs' / 'submodules' / 'xfeat' / 'weights' / filename
        records.append({'repo': 'verlab/accelerated_features', 'file': filename, 'path': str(path),
                        'bytes': path.stat().st_size, 'sha256': sha256(path),
                        'source_commit': json.loads((SOURCES / 'source_manifest.json').read_text())['i3dgs/submodules/xfeat']['commit']})
    (ROOT / 'logs' / 'model_manifest.json').write_text(json.dumps(records, indent=2) + '\n')
    print('MODELS_READY', flush=True)


if __name__ == '__main__':
    main()
