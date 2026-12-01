import os
for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'
os.environ['MPLCONFIGDIR'] = '/tmp/cdl_mpl'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
import sys
import json
import csv
from pathlib import Path
import numpy as np
from scipy.optimize import brentq
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
CONFIG = json.loads((ROOT / 'tcom_t2_code/configs/config.json').read_text())
GRID = np.linspace(0, 3, 6001)
sys.path.insert(0, str(ROOT / 'tcom_t2_code/src'))
import g53

def roots(function, lo, hi):
    grid = GRID[(GRID > lo) & (GRID < hi)]
    grid = np.r_[lo, grid, hi]
    values = np.array([function(float(x)) for x in grid])
    found = []
    for index in np.flatnonzero(values[:-1] * values[1:] < 0):
        found.append(brentq(function, grid[index], grid[index + 1], xtol=1e-13))
    return found

def setup(profile, direction):
    spec = CONFIG['profiles'][profile]
    table = np.array(spec['table'])
    angles = table[:, 4, None] + spec['spreads'][1] * np.array(CONFIG['ray_offsets'])[None, :]
    weights = 10 ** (table[:, 2] / 10)
    weights = np.repeat(weights / weights.sum() / 20, 20)
    frequency = 2 * np.pi * np.cos(np.deg2rad(angles.reshape(-1) - direction))
    def rho(distance):
        return np.sum(weights * np.exp(1j * distance * frequency))
    def q(distance):
        return abs(rho(distance)) ** 2
    def dq(distance):
        exponential = np.exp(1j * distance * frequency)
        return float(2 * np.real(np.sum(weights * 1j * frequency * exponential) * np.conj(np.sum(weights * exponential))))
    return rho, q, dq

def phi(distance, c, q):
    value = q(distance)
    return distance * (c - 1 + 1 / value) if value > 1e-28 else np.inf

def dphi(distance, c, q, dq):
    value = q(distance)
    return c - 1 + 1 / value - distance * dq(distance) / value**2 if value > 1e-28 else np.nan

def fmt(value):
    return 'NA' if value is None or not np.isfinite(value) else f'{value:.9g}'

def main():
    checks = []
    for profile in 'ABC':
        for seed in (1, 7):
            geometry = g53.geometry(seed, profile)
            rho, _, _ = setup(profile, 0)
            azimuth = np.deg2rad(geometry['angles_deg'][:, 1, :].reshape(-1))
            for distance in (0, .1, .383, 1, 3):
                assert abs(rho(distance) - np.sum(geometry['pr'] * np.exp(2j * np.pi * distance * np.cos(azimuth)))) < 2e-14
                projected = np.sum(geometry['pr'] * np.exp(2j * np.pi * distance * geometry['nu']))
                matrix = g53.mm(geometry['ar'] * (geometry['pr'] * np.exp(2j * np.pi * distance * geometry['nu'])), geometry['ar'].conj().T)
                assert abs(projected - np.trace(matrix) / np.trace(geometry['rs'])) < 2e-14
                checks.append(abs(rho(distance) - projected))
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for profile in 'ABC':
        for direction in range(0, 181, 30):
            rho, q, dq = setup(profile, direction)
            if direction in (0, 90):
                axes[direction // 90].plot(GRID, [abs(rho(x)) for x in GRID], label='CDL-' + profile)
            extrema = roots(dq, 1e-8, 3)
            minima = [x for x in extrema if dq(x - 1e-6) < 0 and dq(x + 1e-6) > 0]
            maxima = [x for x in extrema if dq(x - 1e-6) > 0 and dq(x + 1e-6) < 0]
            near = next((x for x in minima if q(x) < .01), None)
            absolute_min = min([0, 3] + minima, key=q)
            for c in (0, 1, 10):
                row = dict(profile='CDL-'+profile, theta_m_deg=direction, c=c, min_abs_on_0_3=fmt(abs(rho(absolute_min))), min_abs_d=fmt(absolute_min), near_zero_d=fmt(near), near_zero_abs=fmt(abs(rho(near)) if near is not None else None))
                keys = ['first_max_d','first_max_abs','first_max_kappa','first_lobe_end_d','opt_d','opt_phi','opt_in_first_lobe','phi_near_zero','global_max_d','global_max_abs','phi_global_max','waiting_threshold_boundary_d','waiting_strict_intervals']
                row.update({key:'NA' for key in keys})
                if near is not None:
                    first = next((x for x in maxima if x > near), None)
                    end = next((x for x in minima if x > near), 3.0)
                    peak = max([near, 3.0] + [x for x in maxima if x > near], key=q)
                    stationary = roots(lambda x: dphi(x,c,q,dq), near, 3)
                    best = min([near, 3] + stationary, key=lambda x: phi(x,c,q))
                    target = phi(best,c,q)
                    crossings = roots(lambda x: phi(x,c,q)-target, 0, near)
                    boundaries = [0] + crossings + [near]
                    intervals = [(a,b) for a,b in zip(boundaries[:-1], boundaries[1:]) if phi((a+b)/2,c,q) > target]
                    row.update(first_max_d=fmt(first), first_max_abs=fmt(abs(rho(first)) if first is not None else None), first_max_kappa=fmt(q(first)/(1-q(first)) if first is not None else None), first_lobe_end_d=fmt(end), opt_d=fmt(best), opt_phi=fmt(target), opt_in_first_lobe=str(near <= best <= end).lower(), phi_near_zero=fmt(phi(near,c,q)), global_max_d=fmt(peak), global_max_abs=fmt(abs(rho(peak))), phi_global_max=fmt(phi(peak,c,q)), waiting_threshold_boundary_d=fmt(intervals[0][0] if intervals else None), waiting_strict_intervals=';'.join(f'({fmt(a)},{fmt(b)})' for a,b in intervals) or 'none')
                rows.append(row)
    with (ROOT/'CDL_TABLE.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys()); writer.writeheader(); writer.writerows(rows)
    matplotlib.rcParams['pdf.fonttype'] = 42
    for axis, direction in zip(axes, (0,90)):
        axis.set(xlabel=r'Displacement $d$ (wavelengths)', title=rf'$\theta_m={direction}^\circ$', xlim=(0,3), ylim=(0,1.02)); axis.grid(alpha=.25); axis.legend()
    axes[0].set_ylabel(r'$|\rho(d)|$'); fig.tight_layout(); fig.savefig(ROOT/'fig_cdl_rho.pdf'); plt.close(fig)
    print('max absolute 2D vs 3D difference', max(checks))
    print('near-zero cases',sum(r['near_zero_d'] != 'NA' for r in rows)//3)
    print('later-lobe cases', [(r['profile'],r['theta_m_deg'],r['c'],r['opt_d']) for r in rows if r['opt_in_first_lobe']=='false'])
    print('no-near cases', [(r['profile'],r['theta_m_deg'],r['min_abs_on_0_3'],r['min_abs_d']) for r in rows if r['c']==0 and r['near_zero_d']=='NA'])
    print('no threshold',[(r['profile'],r['theta_m_deg'],r['c']) for r in rows if r['near_zero_d']!='NA' and r['waiting_threshold_boundary_d']=='NA'])

if __name__ == '__main__':
    main()
