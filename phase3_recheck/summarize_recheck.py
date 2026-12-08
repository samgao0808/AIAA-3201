"""Verify paired evaluations and summarize their variation across seed pairs."""
import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev
import sys

from PIL import Image

METRICS = ('psnr', 'ssim', 'lpips_vgg')
SEEDS = (2000, 3000, 4000, 5000)


def read(path):
    return json.loads(path.read_text())


def write_csv(path, rows):
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(run, output):
    manifest = read(run / 'eval_split/view_sets.json')
    subsets = {key: manifest[key] for key in ('old', 'development')}
    all_names = subsets['old'] + subsets['development']
    scores, paired, per_view, models = [], [], [], []
    for seed in SEEDS:
        for round_id in (1, 2):
            fits, view_scores = {}, {}
            for branch in ('depth', 'seeded'):
                checkpoint = run / str(seed) / f'{branch}{round_id}'
                fit = read(checkpoint / 'fit.json')
                training = read(checkpoint / 'metadata.json')['part3']
                assert training['seed'] == seed + round_id and fit['updates'] == 500
                assert fit['auxiliary_count'] == 150 and fit['depth_weight'] == .05
                fits[branch] = fit
                heldout = read(checkpoint / 'heldout.json')
                assert [row['name'] for row in heldout['views']] == all_names
                assert {path.name for path in (checkpoint / 'heldout').glob('*.png')} == set(all_names)
                view_scores[branch] = {row['name']: row for row in heldout['views']}
                for name in all_names:
                    with Image.open(checkpoint / 'heldout' / name) as image:
                        image.load()
                        assert image.mode == 'RGB' and list(image.size) == manifest['image_size']
                    assert all(math.isfinite(view_scores[branch][name][key]) for key in METRICS)
                for key in METRICS:
                    assert abs(mean(row[key] for row in heldout['views']) - heldout['means'][key]) < 1e-8
                models.append({'seed_base': seed, 'round': round_id, 'branch': branch, 'gaussians': fit['gaussian_nodes'], 'renders': len(all_names)})
            assert fits['depth']['draws'] == fits['seeded']['draws']
            assert fits['seeded']['gaussian_nodes'] > fits['depth']['gaussian_nodes']
            for subset, names in subsets.items():
                common = {'seed_base': seed, 'round': round_id, 'view_set': subset}
                means = {}
                for branch in ('depth', 'seeded'):
                    entries = [view_scores[branch][name] for name in names]
                    means[branch] = {key: mean(row[key] for row in entries) for key in METRICS}
                    scores.append({**common, 'branch': branch, 'views': len(names), **means[branch]})
                    per_view.extend({**common, 'branch': branch, **row} for row in entries)
                paired.append({**common, 'views': len(names), **{f'delta_{key}': means['seeded'][key] - means['depth'][key] for key in METRICS}})
    aggregate = []
    for subset in subsets:
        for round_id in (1, 2):
            for cohort in ('new_seeds', 'all_seeds'):
                group = [row for row in paired if row['view_set'] == subset and row['round'] == round_id and (cohort == 'all_seeds' or row['seed_base'] != 2000)]
                for key in METRICS:
                    differences = [row[f'delta_{key}'] for row in group]
                    favorable = (lambda value: value < 0) if key == 'lpips_vgg' else (lambda value: value > 0)
                    aggregate.append({'view_set': subset, 'round': round_id, 'cohort': cohort, 'metric': key,
                                      'mean_delta': mean(differences), 'sample_sd': stdev(differences),
                                      'min': min(differences), 'max': max(differences),
                                      'favorable_seeds': sum(favorable(value) for value in differences), 'seeds': len(differences)})
    output.mkdir(exist_ok=True)
    for filename, rows in (('scores.csv', scores), ('paired.csv', paired), ('aggregate.csv', aggregate), ('per_view.csv', per_view), ('models.csv', models)):
        write_csv(output / filename, rows)
    (output / 'view_sets.json').write_text(json.dumps(manifest, indent=2))
    validation = {'models': len(models), 'renders': sum(model['renders'] for model in models), 'primary_comparison': 'seeded minus depth', 'aggregates': aggregate}
    (output / 'validation.json').write_text(json.dumps(validation, indent=2))
    print(f"VALIDATED {validation['models']} checkpoints, {validation['renders']} renders", flush=True)


if __name__ == '__main__':
    main(Path(sys.argv[1]), Path(sys.argv[2]))
