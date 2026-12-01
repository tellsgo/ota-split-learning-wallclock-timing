import csv
import json
from pathlib import Path

import numpy as np

from run import GRID, ROOT, SEEDS

bootstrap = np.random.default_rng(73179999).integers(0, 8, (20000, 8))
rows = []
verdict = ['# Verdict', '', 'Percentile intervals use 20,000 paired seed resamples. PASS/FAIL for crossings uses the pre-registered point-estimate rule; the interval describes uncertainty, not an additional pass criterion.', '']
summary = {}
for mode in ('sync', 'pipeline', 'sign'):
    grid = GRID if mode != 'sign' else [.25, .30, .35, .40, .50, .59, .61, .70, 1.11]
    data = {}
    for d in grid:
        entries = []
        for seed in SEEDS:
            matches = list((ROOT / 'results').glob(f'{mode}_{seed}_*.json'))
            found = [json.loads(path.read_text()) for path in matches if float(path.stem.split('_')[-1]) == d]
            if len(found) == 1:
                entries.append(found[0])
        if len(entries) != 8:
            continue
        ce = np.array([entry['ce'] for entry in entries])
        acc = np.array([entry['accuracy'] for entry in entries])
        ci = np.quantile(ce[bootstrap].mean(axis=1), [.025, .975])
        aci = np.quantile(acc[bootstrap].mean(axis=1), [.025, .975])
        rows.append([d, mode, ce.mean(), *ci, acc.mean(), *aci])
        data[d] = ce
    summary[mode] = data
    if mode == 'sign' or len(data) != len(grid):
        continue
    subset = [d for d in grid if .40 <= d <= .80]
    best = min(subset, key=lambda d: data[d].mean())
    check = 'S1' if mode == 'sync' else 'P1'
    passed = (.55 <= best <= .65) if mode == 'sync' else (.57 <= best <= .65)
    verdict.append(f'- **{check}: {"PASS" if passed else "FAIL"}** — minimum at d={best:.2f}, CE={data[best].mean():.6f}.')
    if mode == 'sync':
        selected = [.55, .59, .61, .65]
        winner = min(selected, key=lambda d: data[d].mean())
        delta = data[1.11] - data[winner]
        matrix = np.stack([data[d] for d in selected], axis=1)
        boot_delta = data[1.11][bootstrap].mean(axis=1) - matrix[bootstrap].mean(axis=1).min(axis=1)
        ci = np.quantile(boot_delta, [.025, .975])
        verdict.append(f'- **S2: {"PASS" if ci[0] > 0 else "FAIL"}** — d=1.11 minus selected d={winner:.2f}: {delta.mean():.6f}, 95% CI [{ci[0]:.6f}, {ci[1]:.6f}] (selection repeated per resample).')
    x = np.array([.20, .25, .28, .30, .32, .35, .40])
    values = np.stack([data[d] - data[.59] for d in x], axis=1)

    def crossing(mean):
        for index in range(len(x)-1):
            if mean[index] <= 0 and mean[index+1] > 0:
                return x[index] - mean[index] * (x[index+1]-x[index]) / (mean[index+1]-mean[index])
        return np.nan

    point = crossing(values.mean(axis=0))
    samples = np.array([crossing(sample) for sample in values[bootstrap].mean(axis=1)])
    valid = samples[np.isfinite(samples)]
    ci = np.quantile(valid, [.025, .975]) if len(valid) else [np.nan, np.nan]
    bounds = (.25, .35) if mode == 'sync' else (.22, .32)
    check = 'S3' if mode == 'sync' else 'P2'
    status = 'PASS' if np.isfinite(point) and bounds[0] <= point <= bounds[1] else 'FAIL'
    verdict.append(f'- **{check}: {status}** — crossing={point:.6f}, conditional 95% CI [{ci[0]:.6f}, {ci[1]:.6f}], defined in {len(valid)}/20000 resamples.')

with (ROOT / 'SUMMARY.csv').open('w', newline='') as file:
    writer = csv.writer(file)
    writer.writerow(['d', 'mode', 'mean_ce', 'ce_ci_low', 'ce_ci_high', 'mean_accuracy', 'accuracy_ci_low', 'accuracy_ci_high'])
    writer.writerows(rows)

verdict.extend(['', 'A bootstrap crossing interval is conditional on the pre-registered grid containing an upward crossing. The curve need not be monotone; no extrapolation is used.', ''])
if len(summary['sync']) == 16 and len(summary['pipeline']) == 16 and len(summary['sign']) == 9:
    verdict.extend([
        '## Interpretation and robustness', '',
        '- S1’s winning grid point, 0.55, satisfies the pre-registered tolerance but is outside the theory’s narrower 0.56–0.60 prediction. The grid and noisy CE do not establish a precise optimum or prove that it is before 0.6098.',
        '- P1’s grid minimum at 0.61 is compatible with 0.6098, but the minimum is extremely flat: this does not establish a unique optimum at the extremum.',
        '- P2’s crossing is undefined in 292 of 20,000 bootstrap resamples; its reported interval is conditional on a crossing and extends below the pre-registered interval. A point-estimate PASS is not a confidence claim that the crossing lies inside that interval.',
        '- In the optional sign-correction run at d=0.40, 3/8 calibration estimates picked the wrong sign, and mean CE was 0.689577 versus 0.298844 with exact correction. The other tested displacements had 0/8 wrong signs; the full results are in SUMMARY.csv. Eight seeds do not establish a population error rate.',
        '- For both modes the tested d=0.20 has lower mean CE than the negative-lobe grid winner; the negative-lobe checks are local comparisons, not a global-optimum claim.', ''])
(ROOT / 'VERDICT.md').write_text('\n'.join(verdict))
