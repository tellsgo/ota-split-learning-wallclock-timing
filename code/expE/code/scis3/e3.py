import argparse
import json
import math
import os
import resource
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
from scipy.special import j0

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'code' / 'vendor_s'))
import communication as M

WAVES = 256
GROUP = 128


def validate():
    rng = np.random.default_rng(73179003)
    omega = 2 * np.pi * np.cos(rng.uniform(0, 2 * np.pi, (2000, WAVES)))
    phase = rng.uniform(0, 2 * np.pi, (2000, WAVES))
    initial = np.exp(1j * phase).sum(axis=1) / np.sqrt(WAVES)
    rows = []
    for lag in np.arange(1, 16) / 10:
        shifted = np.exp(1j * (phase + lag * omega)).sum(axis=1) / np.sqrt(WAVES)
        observed = np.mean(shifted * initial.conj())
        expected = float(j0(2 * np.pi * lag))
        rows.append(dict(lag=float(lag), empirical_real=float(observed.real), empirical_imag=float(observed.imag), expected=expected, error=float(abs(observed.real - expected))))
    return dict(fields=2000, waves=WAVES, seed=73179003, rows=rows, passed=all(row['error'] <= .02 for row in rows))


def run(seed, d, mode):
    started = time.time()
    M.C.update(nr=1, messages=8, forward_noise_variance=.1)
    rho = float(j0(2 * np.pi * d))
    correction = 1 if rho >= 0 else -1
    updates = round(4032 * .6098 / d) if mode == 'sync' else 4032
    delay = max(0, math.ceil(d / .05 - 1e-12) - 1) if mode == 'pipeline' else 0
    spacing = d if mode == 'sync' else .05
    z = M.norm(M.cn(M.rng(seed, 101), (8, 2, 4)))
    weights, bias = np.zeros((8, 16)), np.zeros(8)
    opt_weights, opt_bias = M.Adam(weights.shape), M.Adam(bias.shape)
    label_rng, noise_rng, reverse_rng = (M.rng(seed, stream) for stream in (105, 104, 204))
    field_rng = M.rng(seed, 303)
    pending = deque()
    for step in range(updates + delay):
        if step < updates:
            if step % GROUP == 0:
                omega = 2 * np.pi * np.cos(field_rng.uniform(0, 2 * np.pi, (32, 2, WAVES)))
                phi = field_rng.uniform(0, 2 * np.pi, (32, 2, WAVES))
                wave = np.exp(1j * (phi + omega * (step * spacing)))
                increment = np.exp(1j * omega * spacing)
                offset = np.exp(1j * omega * d)
            forward = (wave.sum(axis=2) / np.sqrt(WAVES))[:, None, :]
            reverse = ((wave * offset).sum(axis=2) / np.sqrt(WAVES))[:, None, :]
            wave *= increment
            labels = label_rng.permutation(np.repeat(np.arange(8), 4))
            noise = np.sqrt(.1) * M.cn(noise_rng, (32, 1, 4))
            reverse_noise = .03 * M.cn(reverse_rng, (32, 2, 4))
            selected = z[labels]
            y = np.einsum('bri,bit->brt', forward, M.norm(selected)) + noise
            features = M.features(y)
            _, probabilities, _ = M.decode(features, weights, bias, labels)
            back = M.backward(y, weights, probabilities)
            grad_weights = M.emat(probabilities.T, features) / 32 + .0002 * weights
            grad_bias = probabilities.mean(axis=0)
            amplitude = np.sqrt(np.sum(abs(back) ** 2, axis=1))
            signal = back / np.maximum(amplitude[:, None, :], 1e-30)
            gain, _ = M.qnorm(amplitude)
            returned = (np.einsum('bri,brt->bit', reverse.conj(), signal) + reverse_noise) * gain[:, None, :] * correction
            gradient = M.pull(selected, returned)
            full = np.zeros_like(z)
            np.add.at(full, labels, gradient / 32)
            pending.append(full)
            weights = np.clip(opt_weights.step(weights, grad_weights, .03), -5, 5)
            bias = np.clip(opt_bias.step(bias, grad_bias, .03), -5, 5)
        if step >= delay:
            candidate = z - .1 * pending.popleft()
            tiny = np.sum(abs(candidate) ** 2, axis=1, keepdims=True) < 1e-24
            z = np.where(tiny, z, M.norm(candidate))
    assert not pending and np.isfinite(z).all() and np.isfinite(weights).all()
    test_forward = M.cn(M.rng(seed, 107), (8192, 1, 2))
    test_noise = np.sqrt(.1) * M.cn(M.rng(seed, 109), (8192, 1, 4))
    test_labels = np.tile(np.arange(8), 1024)
    final = M.evaluate(z, weights, bias, test_forward, test_noise, test_labels)
    return dict(seed=seed, d=d, mode=mode, updates=updates, delay=delay, rho=rho, ce=final['ce'], accuracy=1-final['bler'], seconds=time.time()-started, peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--validate', action='store_true')
    parser.add_argument('--seed', type=int)
    parser.add_argument('--d', type=float)
    parser.add_argument('--mode', choices=['sync', 'pipeline'])
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    result = validate() if args.validate else run(args.seed, args.d, args.mode)
    target = Path(args.output)
    temporary = target.with_suffix('.tmp')
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    os.replace(temporary, target)
    print(json.dumps(result), flush=True)
    if args.validate and not result['passed']:
        sys.exit(1)
