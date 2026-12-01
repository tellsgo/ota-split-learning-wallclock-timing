import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
GRID = [.20, .25, .28, .30, .32, .35, .40, .45, .50, .55, .59, .61, .65, .70, .80, 1.11]
indices = np.random.default_rng(73179999).integers(0, 8, (20000, 8))


def crossing(values):
    for index in range(6):
        if values[index] <= 0 < values[index + 1]:
            return GRID[index] - values[index] * (GRID[index + 1] - GRID[index]) / (values[index + 1] - values[index])
    return float('nan')


rows = []
lines = ['# E1 and E3 verdict', '', 'E2 results: see `VERDICT_E2.md`.', '', 'E1: 20,000 paired seed-bootstrap resamples; crossing intervals are conditional on an upward crossing.', '']
for mode, reference in [('sync', .59), ('pipeline', .61)]:
    data = np.array([[json.loads((ROOT / 'results' / 'e1' / f'{seed}_{distance:.2f}_{mode}.json').read_text())['ce'] for seed in range(73172001, 73172009)] for distance in GRID])
    mean = data.mean(axis=1)
    boot = data[:, indices].mean(axis=-1)
    for index, distance in enumerate(GRID):
        low, high = np.quantile(boot[index], [.025, .975])
        rows.append(['E1', mode, '0.1', distance, mean[index], low, high, '0.1'])
    reference_index = GRID.index(reference)
    point = crossing(mean[:7] - mean[reference_index])
    crossings = np.array([crossing(boot[:7, index] - boot[reference_index, index]) for index in range(20000)])
    valid = crossings[np.isfinite(crossings)]
    low, high = np.quantile(valid, [.025, .975]) if len(valid) else (float('nan'), float('nan'))
    lobe = [index for index, distance in enumerate(GRID) if .40 <= distance <= .80]
    minimum = min(lobe, key=lambda index: mean[index])
    crossing_pass = (.25 <= point <= .35) if mode == 'sync' else (len(valid) > 0 and (high < .305 or low > .305))
    minimum_pass = .55 <= GRID[minimum] <= .65
    lines.append(f'- {mode}: crossing {point:.6f}, conditional 95% CI [{low:.6f}, {high:.6f}] ({len(valid)}/20000 defined): {"MET" if crossing_pass else "NOT MET"}; negative-lobe minimum d={GRID[minimum]:.2f}, CE={mean[minimum]:.6f}: {"MET" if minimum_pass else "NOT MET"}.')

summary = ROOT / 'SUMMARY.csv'
with summary.open(newline='') as source:
    reader = csv.reader(source)
    header = next(reader)
    previous = [row for row in reader if row and row[0] != 'E1']
with summary.open('w', newline='') as output:
    writer = csv.writer(output)
    writer.writerow(header)
    writer.writerows(previous + rows)
lines.extend(['', 'E3: NOT RUN; trajectory construction and empirical validation remain outstanding.'])
(ROOT / 'VERDICT.md').write_text('\n'.join(lines) + '\n')
