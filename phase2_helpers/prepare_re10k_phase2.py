"""Freeze phase-two Re10k-1 inputs and verify them without reconstruction or GPU use."""
import argparse
import csv
import hashlib
from io import BytesIO, StringIO
import json
import math
from pathlib import Path
from zipfile import ZipFile

from PIL import Image


def sha256(blob):
    return hashlib.sha256(blob).hexdigest()


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode('utf-8')


def write_frozen(path, blob):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != blob:
            raise RuntimeError(f'Refusing to change an existing frozen file: {path}')
    else:
        with path.open('xb') as stream:
            stream.write(blob)


def prepare(archive_path, phase1_split, output):
    if archive_path.stat().st_size != 907755770:
        raise RuntimeError('Unexpected archive size; check the Project4.zip upload.')
    previous = json.loads(phase1_split.read_text(encoding='utf-8'))
    rows = []
    with ZipFile(archive_path) as archive:
        paths = sorted(n for n in archive.namelist()
                       if n.startswith('Re10k-1/images/') and n.endswith('.png')
                       and '/.ipynb_checkpoints/' not in n)
        names = [Path(n).name for n in paths]
        if names != [f'{i:05d}.png' for i in range(279)]:
            raise RuntimeError('Expected exactly the original frames 00000.png through 00278.png.')
        test = names[::8]
        if previous['test_images'] != test:
            raise RuntimeError('The 35 held-out frames differ from the previous experiment.')
        full = [name for name in names if name not in set(test)]
        sparse = names[1::30]
        if (len(full), len(sparse), len(test)) != (244, 10, 35):
            raise RuntimeError('Unexpected split counts.')
        if set(full) & set(test) or set(sparse) & set(test) or not set(sparse) <= set(full):
            raise RuntimeError('Split overlap or subset constraint failed.')
        if not set(previous['train_images']) <= set(full):
            raise RuntimeError('Previous training images were not preserved in the full pool.')
        groups = {'full': full, 'sparse': sparse, 'test': test}
        for name, path in zip(names, paths):
            blob = archive.read(path)  # verifies ZIP member CRC
            with Image.open(BytesIO(blob)) as image:
                image.load()  # decode the full PNG, not only its header
                if image.format != 'PNG' or image.size != (256, 256) or image.mode != 'RGB':
                    raise RuntimeError(f'Unexpected image format, dimensions or color mode: {name}')
            for group, selected in groups.items():
                if name in selected:
                    write_frozen(output / group / 'images' / name, blob)
            rows.append({
                'frame_id': int(Path(name).stem), 'filename': name,
                'bytes': len(blob), 'sha256': sha256(blob),
                'full_train': int(name in full), 'sparse_train': int(name in sparse),
                'held_out_test': int(name in test),
            })

        reference_hashes = {}
        for filename in ['cameras.json', 'intrinsics.json']:
            blob = archive.read('Re10k-1/' + filename)
            data = json.loads(blob)
            if filename == 'cameras.json':
                if sorted(item['image_name'] for item in data) != names:
                    raise RuntimeError('Reference camera records do not match source images.')
                for item in data:
                    if len(item['cam_quat']) != 4 or len(item['cam_trans']) != 3:
                        raise RuntimeError('Unexpected reference pose dimensions.')
                    if not all(math.isfinite(x) for x in item['cam_quat'] + item['cam_trans']):
                        raise RuntimeError('Invalid reference pose values.')
            else:
                if not all(math.isfinite(data[k]) for k in ['fx', 'fy', 'cx', 'cy']):
                    raise RuntimeError('Invalid reference intrinsics.')
                if data['fx'] <= 0 or data['fy'] <= 0:
                    raise RuntimeError('Reference focal lengths must be positive.')
            write_frozen(output / 'reference' / filename, blob)
            reference_hashes[filename] = sha256(blob)

    for group, selected in groups.items():
        actual = sorted(p.name for p in (output / group / 'images').iterdir() if p.is_file())
        if actual != selected:
            raise RuntimeError(f'Unexpected extra or missing input files in {group}/images.')
        if sorted(p.name for p in (output / group).iterdir()) != ['images']:
            raise RuntimeError(f'{group} input must contain images only; reference data must stay separate.')
        write_frozen(output / 'manifests' / f'{group}.txt', ('\n'.join(selected) + '\n').encode('utf-8'))

    scene_digest = sha256(''.join(f"{r['filename']}\t{r['sha256']}\n" for r in rows).encode('ascii'))
    protocol = {
        'version': 1, 'scene': 'Re10k-1', 'source_image_count': 279,
        'image_width': 256, 'image_height': 256, 'image_mode': 'RGB',
        'full_images': full, 'sparse_images': sparse, 'test_images': test,
        'test_selection': 'Original frame IDs divisible by 8, identical to phase-one held-out list.',
        'sparse_selection': {
            'reference': 'original source frame IDs, before removing test views',
            'offset': 1, 'stride': 30,
            'frame_ids': [int(Path(name).stem) for name in sparse],
        },
        'source_scene_sha256': scene_digest,
        'reference_sha256': reference_hashes,
        'pose_policy': 'full/ and sparse/ contain images only. Reference poses and intrinsics are evaluation-only and are not supplied to reconstruction.',
        'evaluation_note': 'The camera-coordinate convention, scale alignment and held-out render protocol must be validated before reporting ATE or test image metrics.',
    }
    canonical = json.dumps(protocol, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')
    protocol_digest = sha256(canonical)
    write_frozen(output / 'protocol.json', json_bytes(protocol))
    write_frozen(output / 'protocol.sha256', (protocol_digest + '\n').encode('ascii'))
    buffer = StringIO(newline='')
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    write_frozen(output / 'manifests' / 'images.csv', buffer.getvalue().encode('utf-8'))
    summary = {
        'status': 'passed', 'raw_images_checked': 279, 'full_train_count': 244,
        'sparse_train_count': 10, 'held_out_test_count': 35,
        'test_overlap_with_full': 0, 'test_overlap_with_sparse': 0,
        'sparse_is_subset_of_full': True, 'test_matches_phase1': True,
        'zip_crc_and_png_decode': 'passed for all 279 source images',
        'source_and_output_images_byte_identical': True,
        'input_directories_images_only': True,
        'protocol_sha256': protocol_digest,
        'source_scene_sha256': scene_digest,
        'unique_source_image_bytes': sum(row['bytes'] for row in rows),
        'stored_image_bytes': sum(row['bytes'] * (row['full_train'] + row['sparse_train'] + row['held_out_test']) for row in rows),
        'sparse_frame_ids': protocol['sparse_selection']['frame_ids'],
    }
    write_frozen(output / 'validation.json', json_bytes(summary))
    print('OUTPUT:', output.resolve())
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('archive', type=Path)
    parser.add_argument('phase1_split', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    prepare(args.archive, args.phase1_split, args.output)
