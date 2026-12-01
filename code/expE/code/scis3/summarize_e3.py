import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
GRID = [.25, .28, .30, .32, .35, .40, .59, .61, 1.11]
indices = np.random.default_rng(73179999).integers(0, 8, (20000, 8))


def crossing(values):
    for index in range(5):
        if values[index] <= 0 < values[index + 1]:
            return GRID[index] - values[index] * (GRID[index + 1] - GRID[index]) / (values[index + 1] - values[index])
    return float('nan')


rows = []
lines = ['# E3 verdict', '', 'Earlier experiments: `VERDICT_E1.md` and `VERDICT_E2.md`.', '', 'Eight paired seeds; percentile 95% bootstrap intervals use 20,000 resamples. Crossing intervals are conditional on an observed upward crossing; there is no extrapolation below 0.25.', '', 'The field resets independently every 128 exchanges for each of 32 batch lanes. This tests finite correlated trajectory segments, not a single uninterrupted trajectory.', '']
for mode, reference in [('sync', .59), ('pipeline', .61)]:
    data = np.array([[json.loads((ROOT / 'results' / 'e3' / f'{seed}_{distance:.2f}_{mode}.json').read_text())['ce'] for seed in range(73172001, 73172009)] for distance in GRID])
    mean = data.mean(axis=1)
    boot = data[:, indices].mean(axis=-1)
    for index, distance in enumerate(GRID):
        low, high = np.quantile(boot[index], [.025, .975])
        rows.append(['E3', mode, '0.1', distance, mean[index], low, high, '0.1'])
    reference_index = GRID.index(reference)
    point = crossing(mean - mean[reference_index])
    samples = np.array([crossing(boot[:, index] - boot[reference_index, index]) for index in range(20000)])
    valid = samples[np.isfinite(samples)]
    low, high = np.quantile(valid, [.025, .975]) if len(valid) else (float('nan'), float('nan'))
    lines.append(f'## {mode}')
    lines.append(f'- Crossing: {point:.6f}; conditional 95% CI [{low:.6f}, {high:.6f}], {len(valid)}/20000 bootstrap samples defined.')
    for distance in (.40, 1.11):
        comparator = GRID.index(distance)
        delta = mean[reference_index] - mean[comparator]
        lower, upper = np.quantile(boot[reference_index] - boot[comparator], [.025, .975])
        status = 'YES' if upper < 0 else ('NO' if lower > 0 else 'INCONCLUSIVE')
        lines.append(f'- Waiting at {reference:.2f} versus {distance:.2f}: CE difference {delta:+.6f}, paired 95% CI [{lower:+.6f}, {upper:+.6f}]; supported as better: {status}.')
    lines.append('')
summary = ROOT / 'SUMMARY.csv'
with summary.open(newline='') as source:
    reader = csv.reader(source)
    header = next(reader)
    previous = [row for row in reader if row and row[0] != 'E3']
with summary.open('w', newline='') as output:
    writer = csv.writer(output)
    writer.writerow(header)
    writer.writerows(previous + rows)
(ROOT / 'VERDICT.md').write_text('\n'.join(lines) + '\n')
