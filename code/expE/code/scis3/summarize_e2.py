import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
GRID = [.20, .25, .28, .30, .32, .35, .40, .45, .50, .55, .59, .61, .65, .70, .80, 1.11]
STEPS = [.03, .1, .3]
SEEDS = range(73172001, 73172009)
indices = np.random.default_rng(73179999).integers(0, 8, (20000, 8))
data = np.empty((3, len(GRID), 8))
for step_index, step in enumerate(STEPS):
    for grid_index, distance in enumerate(GRID):
        for seed_index, seed in enumerate(SEEDS):
            path = ROOT / 'results' / 'e2' / f'{seed}_{distance:.2f}_{step:.2f}.json'
            record = json.loads(path.read_text())
            assert (record['seed'], record['d'], record['lr'], record['mode']) == (seed, distance, step, 'sync')
            data[step_index, grid_index, seed_index] = record['ce']

bootstrap = data[:, :, indices].mean(axis=-1)
means = data.mean(axis=-1)
near = np.array(GRID[:7])
reference = GRID.index(.59)


def crossing(values):
    for index in range(len(near) - 1):
        if values[index] <= 0 < values[index + 1]:
            return near[index] - values[index] * (near[index + 1] - near[index]) / (values[index + 1] - values[index])
    return float('nan')


lines = ['# E2 results', '', '20,000 paired seed-bootstrap resamples; crossing intervals conditional on an upward crossing. Best step is reselected at each displacement in every resample.', '']
rows = []
for arm in range(4):
    label = str(STEPS[arm]) if arm < 3 else 'best_per_d'
    curve = means[arm] if arm < 3 else means.min(axis=0)
    samples = bootstrap[arm] if arm < 3 else bootstrap.min(axis=0)
    for grid_index, distance in enumerate(GRID):
        low, high = np.quantile(samples[grid_index], [.025, .975])
        selected = STEPS[int(np.argmin(means[:, grid_index]))] if arm == 3 else STEPS[arm]
        rows.append(['E2', 'sync', label, distance, curve[grid_index], low, high, selected])
    point = crossing(curve[:7] - curve[reference])
    sample_crossings = np.array([crossing(samples[:7, sample] - samples[reference, sample]) for sample in range(20000)])
    valid = sample_crossings[np.isfinite(sample_crossings)]
    interval = np.quantile(valid, [.025, .975]) if len(valid) else [float('nan')] * 2
    minimum = int(np.argmin(curve))
    lobe = [index for index, distance in enumerate(GRID) if .40 <= distance <= .80]
    lobe_minimum = min(lobe, key=lambda index: curve[index])
    status = ('PASS' if np.isfinite(point) and .25 <= point <= .35 else 'FAIL') if arm < 3 else 'descriptive'
    lines.append(f'- Step {label}: {status}; crossing {point:.6f}, conditional 95% CI [{interval[0]:.6f}, {interval[1]:.6f}], {len(valid)}/20000 defined; global grid minimum d={GRID[minimum]:.2f}, CE={curve[minimum]:.6f}; minimum in [0.40, 0.80] at d={GRID[lobe_minimum]:.2f}, CE={curve[lobe_minimum]:.6f}.')

with (ROOT / 'SUMMARY.csv').open('w', newline='') as output:
    writer = csv.writer(output)
    writer.writerow(['experiment', 'schedule', 'step', 'd', 'mean_ce', 'ci_low', 'ci_high', 'selected_step'])
    writer.writerows(rows)
(ROOT / 'VERDICT.md').write_text('\n'.join(lines) + '\n\nE1 and E3: NOT RUN; no verdict.\n')
