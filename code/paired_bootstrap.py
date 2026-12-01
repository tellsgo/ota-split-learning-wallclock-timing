#!/usr/bin/env python3
"""Reproduce original crossings and bootstrap paired schedule differences; no training."""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
GRID = np.array([.20, .25, .28, .30, .32, .35, .40])
SEEDS = range(73172001, 73172009)
N = 20000
BOOT = np.random.default_rng(73179999).integers(0, 8, (N, 8))

def load(condition, mode, d, seed):
    if condition == 'A':
        paths = list((ROOT / 'evidence/expA_20261117/results').glob(f'{mode}_{seed}_*.json'))
        paths = [p for p in paths if float(p.stem.split('_')[-1]) == d]
    else:
        paths = [ROOT / f'evidence/expE1_20261118/e1/{seed}_{d:.2f}_{mode}.json']
    assert len(paths) == 1 and paths[0].is_file(), (condition, mode, d, seed, paths)
    obj = json.loads(paths[0].read_text())
    assert obj['seed'] == seed and obj['mode'] == mode and abs(obj['d'] - d) < 1e-9
    return obj['ce']

def crossings(condition, mode, reference):
    values = np.array([[load(condition, mode, d, s) for d in GRID] for s in SEEDS])
    ref = np.array([load(condition, mode, reference, s) for s in SEEDS])
    differences = values - ref[:, None]
    def crossing(curve):
        for i in range(len(GRID) - 1):
            if curve[i] <= 0 and curve[i + 1] > 0:
                return GRID[i] - curve[i] * (GRID[i + 1] - GRID[i]) / (curve[i + 1] - curve[i])
        return np.nan
    return crossing(differences.mean(axis=0)), np.array([crossing(x) for x in differences[BOOT].mean(axis=1)])

def report(label, point, samples):
    valid = samples[np.isfinite(samples)]
    ci = np.quantile(valid, [.025, .975])
    print(f'{label}: {point:.6f} [{ci[0]:.6f}, {ci[1]:.6f}], {len(valid)}/{N} defined')
    return point, ci, len(valid)

expected = {('A','sync'):(.292614,.277527,.310244,20000), ('A','pipeline'):(.263172,.214635,.283222,19708), ('E1','sync'):(.240108,.204496,.290692,17359), ('E1','pipeline'):(.235326,.202806,.282997,16494)}
for condition in ('A', 'E1'):
    data = {}
    for mode in ('sync', 'pipeline'):
        ref = .61 if condition == 'E1' and mode == 'pipeline' else .59
        data[mode] = crossings(condition, mode, ref)
        p, ci, count = report(f'{condition} {mode} original ref={ref:.2f}', *data[mode])
        want = expected[condition, mode]
        assert tuple(round(float(v), 6) for v in (p, *ci)) == want[:3] and count == want[3], (condition, mode, p, ci, count)
    report(f'{condition} difference original references', data['sync'][0]-data['pipeline'][0], data['sync'][1]-data['pipeline'][1])
    if condition == 'E1':
        data['pipeline'] = crossings(condition, 'pipeline', .59)
        report('E1 pipeline common ref=0.59', *data['pipeline'])
        report('E1 difference common ref=0.59', data['sync'][0]-data['pipeline'][0], data['sync'][1]-data['pipeline'][1])
