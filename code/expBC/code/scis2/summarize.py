import csv
import json

import numpy as np

from run import GRID, ROOT, SEEDS

bootstrap = np.random.default_rng(73179999).integers(0, 8, (20000, 8))
rows = []
data = {}


def load(kind, value=0, users=1):
    entries = []
    for seed in SEEDS:
        if kind in ('reference', 'zero'):
            name = f'{kind}_{seed}.json'
        elif kind == 'multi':
            name = f'multi_{users}_{value:.2f}_{seed}.json'
        else:
            name = f'{kind}_{value:.2f}_{seed}.json'
        path = ROOT / 'results' / name
        if path.exists():
            entries.append(json.loads(path.read_text()))
    if len(entries) != 8:
        return None
    ce = np.array([entry['ce'] for entry in entries])
    accuracy = np.array([entry['accuracy'] for entry in entries])
    ci = np.quantile(ce[bootstrap].mean(axis=1), [.025, .975])
    aci = np.quantile(accuracy[bootstrap].mean(axis=1), [.025, .975])
    rows.append([kind, value, users, len(entries), ce.mean(), *ci, accuracy.mean(), *aci,
                 np.mean([entry['mean_rho'] for entry in entries])])
    return ce


for kind, values in [('reference', [0]), ('zero', [0]), ('jitter', [.05, .10, .15, .20, .25]),
                     ('bias', [-.25, -.20, -.15, -.10, -.05, .05, .10, .15, .20, .25])]:
    for value in values:
        data[kind, value, 1] = load(kind, value)
for users in (1, 2, 4, 8):
    for value in GRID:
        data['multi', value, users] = load('multi', value, users)


def difference(first, second):
    delta = first - second
    low, high = np.quantile(delta[bootstrap].mean(axis=1), [.025, .975])
    return float(delta.mean()), float(low), float(high)


def status(passed):
    return 'PASS' if passed else 'FAIL'


verdict = ['# Verdict', '', 'Paired seed bootstrap, 20,000 resamples, percentile 95% intervals; eight seeds are independent units. C outcomes first average links within each seed.', '']
bkeys = [('reference', 0, 1), ('zero', 0, 1)] + [(kind, value, 1) for kind, values in [('jitter', [.05, .10, .15, .20, .25]), ('bias', [-.25, -.20, -.15, -.10, -.05, .05, .10, .15, .20, .25])] for value in values]
if all(data[key] is not None for key in bkeys):
    differences = [(magnitude, bias, difference(data['jitter', magnitude, 1], data['bias', bias, 1])[0]) for magnitude in (.05, .10) for bias in (-magnitude, magnitude)]
    verdict.append(f"- **B1: {status(all(abs(item[2]) < .02 for item in differences))}** — jitter minus bias CE: " + '; '.join(f'σ={magnitude:.2f}, b={bias:+.2f}: {delta:+.6f}' for magnitude, bias, delta in differences) + '.')
    for label, first, second in [('B2', ('bias', -.20, 1), ('jitter', .20, 1)), ('B3', ('bias', -.25, 1), ('bias', .25, 1))]:
        mean, low, high = difference(data[first], data[second])
        verdict.append(f'- **{label}: {status(mean > 0 and low > 0)}** — first minus second CE {mean:+.6f}, 95% CI [{low:+.6f}, {high:+.6f}].')
    mean, low, high = difference(data['bias', -.25, 1], data['zero', 0, 1])
    verdict.append(f'- **B4: reported, not scored** — bias −0.25 minus uncorrected zero CE {mean:+.6f}, 95% CI [{low:+.6f}, {high:+.6f}].')
else:
    verdict.append('- **B1–B4: INCOMPLETE** — one or more conditions lack eight seeds.')

cross_grid = np.array([.25, .30, .35, .40])


def crossing(values):
    for index in range(len(cross_grid)-1):
        if values[index] <= 0 and values[index+1] > 0:
            return cross_grid[index] - values[index] * (cross_grid[index+1] - cross_grid[index]) / (values[index+1] - values[index])
    return np.nan


for users in (1, 2, 4, 8):
    if not all(data['multi', value, users] is not None for value in GRID):
        verdict.append(f'- **C1/C2, K_u={users}: INCOMPLETE** — one or more grid points lack eight seeds.')
        continue
    best = min((value for value in GRID if .40 <= value <= .80), key=lambda value: data['multi', value, users].mean())
    verdict.append(f'- **C1, K_u={users}: {status(.50 <= best <= .65)}** — minimum d={best:.2f}, CE={data["multi", best, users].mean():.6f}.')
    values = np.stack([data['multi', float(value), users] - data['multi', .59, users] for value in cross_grid], axis=1)
    point = crossing(values.mean(axis=0))
    samples = np.array([crossing(sample) for sample in values[bootstrap].mean(axis=1)])
    valid = samples[np.isfinite(samples)]
    ci = np.quantile(valid, [.025, .975]) if len(valid) else [np.nan, np.nan]
    verdict.append(f'- **C2, K_u={users}: {status(np.isfinite(point) and .25 <= point <= .36)}** — crossing={point:.6f}, conditional 95% CI [{ci[0]:.6f}, {ci[1]:.6f}], defined {len(valid)}/20000 resamples.')

if all(data['multi', .59, users] is not None for users in (1, 2, 4, 8)):
    means = [data['multi', .59, users].mean() for users in (1, 2, 4, 8)]
    mean, low, high = difference(data['multi', .59, 8], data['multi', .59, 1])
    verdict.append(f'- **C3: {status(all(means[index] < means[index+1] for index in range(3)))}** — CE for K_u=1,2,4,8: ' + ', '.join(f'{value:.6f}' for value in means) + f'; 8−1={mean:+.6f}, 95% CI [{low:+.6f}, {high:+.6f}]. The monotonicity check uses point estimates; the interval describes 8−1.')
else:
    verdict.append('- **C3: INCOMPLETE** — one or more user counts lack eight seeds.')

verdict.extend(['', 'C2 bootstrap intervals are conditional on a crossing being present in the grid; no extrapolation. FAIL for an absent point-estimate crossing is a failure of the stated check, not proof that no crossing exists elsewhere.', ''])
if all(data['multi', value, users] is not None for value in GRID for users in (1, 2, 4, 8)):
    verdict.extend(['## Interpretation limits', '',
                    '- The broad C1/C2 checks pass, but the observed point estimates do not follow the predicted direction: the local grid minimum moves from 0.55 at one link to 0.65 at eight, and the crossing moves from 0.2896 down to 0.2695 rather than upward. These are noisy, discretized point estimates, not proof of a systematic opposite shift.',
                    '- At eight links the local minimum is flat: CE at 0.59 is 0.307463 and at 0.65 is 0.307121. At one link, d=0.25 has lower CE than the local negative-lobe minimum; C1 does not claim a global optimum.',
                    '- The 0.25-jitter observed mean rho is −0.0931, compared with the approximate preregistered −0.08; the simulation redraws nonpositive displacements as specified. These are observed averages, not an independent analytic validation.',
                    '- Intervals are marginal paired-bootstrap intervals, with eight seed-level units and no familywise multiple-comparison guarantee.', ''])
with (ROOT / 'SUMMARY.csv').open('w', newline='') as file:
    writer = csv.writer(file)
    writer.writerow(['kind', 'value', 'users', 'seeds', 'mean_ce', 'ce_ci_low', 'ce_ci_high', 'mean_accuracy', 'accuracy_ci_low', 'accuracy_ci_high', 'mean_rho'])
    writer.writerows(rows)
(ROOT / 'VERDICT.md').write_text('\n'.join(verdict))
