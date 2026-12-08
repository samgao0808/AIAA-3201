"""Create original/render comparisons and report TRAINING-view PSNR only."""
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw

root = Path(sys.argv[1])
rendered = root / 'train' / 'ours_2000' / 'renders'
truth = root / 'train' / 'ours_2000' / 'gt'
names = sorted(p.name for p in rendered.glob('*.png'))
if len(names) != 64:
    raise RuntimeError(f'Expected 64 rendered training views; found {len(names)}')
scores = []
for name in names:
    with Image.open(rendered / name) as pred, Image.open(truth / name) as gt:
        error = (np.asarray(pred.convert('RGB'), dtype=np.float64) / 255
                 - np.asarray(gt.convert('RGB'), dtype=np.float64) / 255)
        mse = float(np.mean(error * error))
        scores.append(float(-10 * np.log10(max(mse, 1e-12))))
result = {
    'scope': 'TRAINING-view reconstruction only; NOT held-out novel-view evaluation',
    'rendered_views': len(names), 'iterations': 2000,
    'mean_training_PSNR_dB': float(np.mean(scores)),
    'median_training_PSNR_dB': float(np.median(scores)),
    'held_out_test_views_used': 0,
}
(root / 'render_summary.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
selected = [names[round(i * (len(names) - 1) / 5)] for i in range(6)]
canvas = Image.new('RGB', (512, 6 * 280 + 28), 'white')
draw = ImageDraw.Draw(canvas)
draw.text((5, 5), 'Original training image', fill='black')
draw.text((261, 5), '3DGS render (2000 iterations)', fill='black')
for i, name in enumerate(selected):
    y = 28 + i * 280
    for x, directory in [(0, truth), (256, rendered)]:
        with Image.open(directory / name) as frame:
            canvas.paste(frame.convert('RGB').resize((256, 256)), (x, y))
    draw.text((5, y + 258), name, fill='black')
canvas.save(root / 'comparison.jpg', quality=92)
print('RENDER_SUMMARY:', json.dumps(result, indent=2), flush=True)
print('Comparison preview:', root / 'comparison.jpg', flush=True)
