"""Freeze new score-independent views from the existing dense DL3DV-2 split."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

from PIL import Image


def rgb_hash(path, expected_size):
    with Image.open(path) as image:
        if image.size != tuple(expected_size):
            raise ValueError(f"Unexpected image dimensions: {path}, {image.size}")
        return hashlib.sha256(image.convert('RGB').tobytes()).hexdigest()


def frame_index(name):
    return int(Path(name).stem.rsplit('_', 1)[-1])


def choose_views(names, image_hashes, sparse, old, count=24):
    excluded = {image_hashes[name] for name in sparse + old}
    candidates = []
    for name in sorted(names, key=frame_index):
        digest = image_hashes[name]
        if digest not in excluded:
            excluded.add(digest)
            candidates.append((name, digest))
    if len(candidates) < count:
        raise ValueError(f'Only {len(candidates)} distinct calibrated candidates')
    return [candidates[(2 * i + 1) * len(candidates) // (2 * count)] for i in range(count)], len(candidates)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('split', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--archive-audit', type=Path)
    args = parser.parse_args()
    split = json.loads((args.split / 'split.json').read_text())
    cameras_path = args.split / 'cameras.json'
    cameras = json.loads(cameras_path.read_text())
    calibrated = {row['image_name'] for row in cameras}
    old = split['test']
    sparse = split['sparse']
    size = split['image_size']
    sparse_hashes = {name: rgb_hash(args.split / 'sparse/images' / name, size) for name in sparse}
    old_hashes = {name: rgb_hash(args.split / 'test' / name, size) for name in old}
    if set(old_hashes.values()) & set(sparse_hashes.values()):
        raise ValueError('Existing test and sparse images overlap by decoded RGB')
    if args.archive_audit:
        audit = json.loads(args.archive_audit.read_text())
        assert audit['old_rgb_sha256'] == old_hashes and audit['sparse_rgb_sha256'] == sparse_hashes
        chosen = list(audit['development_rgb_sha256'].items())
        candidate_count = audit['candidates']
        assert set(dict(chosen)) <= set(split['train'])
        assert set(dict(chosen).values()).isdisjoint(set(old_hashes.values()) | set(sparse_hashes.values()))
        assert all(rgb_hash(args.split / 'full/images' / name, size) == digest for name, digest in chosen)
    else:
        names = set(split['train']) & calibrated - set(sparse) - set(old)
        hashes = {name: rgb_hash(args.split / 'full/images' / name, size) for name in names}
        chosen, candidate_count = choose_views(names, hashes | sparse_hashes | old_hashes, sparse, old)
    dev = [name for name, _ in chosen]
    if len(set(dev)) != 24 or len(set(dict(chosen).values())) != 24 or not set(old + sparse + dev) <= calibrated:
        raise ValueError('View selection failed camera coverage checks')
    args.output.mkdir()
    test = args.output / 'test'
    test.mkdir()
    for name in old:
        (test / name).symlink_to((args.split / 'test' / name).resolve(strict=True))
    for name in dev:
        (test / name).symlink_to((args.split / 'full/images' / name).resolve(strict=True))
    (args.output / 'sparse').symlink_to((args.split / 'sparse').resolve(strict=True), target_is_directory=True)
    shutil.copyfile(cameras_path, args.output / 'cameras.json')
    (args.output / 'split.json').write_text(json.dumps({**split, 'test': old + dev}, indent=2))
    record = {
        'rule': '24 quantile-midpoint samples in original temporal order among calibrated, distinct dense photos excluded from the Part 3 sparse inputs and old test',
        'candidates': candidate_count, 'original_split_sha256': hashlib.sha256((args.split / 'split.json').read_bytes()).hexdigest(),
        'old': old, 'development': dev, 'sparse': sparse, 'image_size': size,
        'old_rgb_sha256': old_hashes, 'development_rgb_sha256': dict(chosen), 'sparse_rgb_sha256': sparse_hashes,
        'nearest_sparse_frame_distance': {name: min(abs(frame_index(name) - frame_index(x)) for x in sparse) for name in dev},
    }
    (args.output / 'view_sets.json').write_text(json.dumps(record, indent=2))
    print(f'FROZEN: {len(old)} old + {len(dev)} new views from {candidate_count} distinct candidates', flush=True)


if __name__ == '__main__':
    main()
