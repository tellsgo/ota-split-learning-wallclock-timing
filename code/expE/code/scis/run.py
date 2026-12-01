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
import core as S
import communication as M

GRID = [.20, .25, .28, .30, .32, .35, .40, .45, .50, .55, .59, .61, .65, .70, .80, 1.11]
SEEDS = list(range(73172001, 73172009))
TUNE = [73170001, 73170002]


def run(seed, d, mode, lr, count=None):
    started = time.time()
    M.C.update(nr=1, messages=8, forward_noise_variance=.1)
    rho = float(j0(2 * np.pi * d))
    correction = 1 if rho >= 0 else -1
    if mode == 'sign':
        _, alpha, _ = S.calibrate(seed, S.geo('isotropic', d, nr=1), 64)
        correction = 1 if alpha.real >= 0 else -1
    updates = count if count is not None else (round(4032 * .6098 / d) if mode in ('sync', 'sign') else 4032)
    delay = max(0, math.ceil(d / .05 - 1e-12) - 1) if mode == 'pipeline' else 0
    z = M.norm(M.cn(M.rng(seed, 101), (8, 2, 4)))
    weights = np.zeros((8, 16))
    bias = np.zeros(8)
    opt_weights, opt_bias = M.Adam(weights.shape), M.Adam(bias.shape)
    label_rng, forward_rng, innovation_rng = (M.rng(seed, stream) for stream in (105, 103, 203))
    noise_rng, reverse_rng = M.rng(seed, 104), M.rng(seed, 204)
    pending = deque()
    for step in range(updates + delay):
        if step < updates:
            labels = label_rng.permutation(np.repeat(np.arange(8), 4))
            forward = M.cn(forward_rng, (32, 1, 2))
            reverse = rho * forward + np.sqrt(max(0, 1 - rho * rho)) * M.cn(innovation_rng, (32, 1, 2))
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
            candidate = z - lr * pending.popleft()
            tiny = np.sum(abs(candidate) ** 2, axis=1, keepdims=True) < 1e-24
            z = np.where(tiny, z, M.norm(candidate))
    assert not pending and np.isfinite(z).all() and np.isfinite(weights).all()
    test_forward = M.cn(M.rng(seed, 107), (8192, 1, 2))
    test_noise = np.sqrt(.1) * M.cn(M.rng(seed, 109), (8192, 1, 4))
    test_labels = np.tile(np.arange(8), 1024)
    final = M.evaluate(z, weights, bias, test_forward, test_noise, test_labels)
    return dict(seed=seed, d=d, mode=mode, lr=lr, updates=updates, delay=delay, rho=rho,
                correction=correction, ce=final['ce'], accuracy=1-final['bler'], seconds=time.time()-started,
                peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--d', type=float, required=True)
    parser.add_argument('--mode', choices=['sync', 'pipeline', 'sign'], required=True)
    parser.add_argument('--lr', type=float, required=True)
    parser.add_argument('--count', type=int)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    result = run(args.seed, args.d, args.mode, args.lr, args.count)
    target = Path(args.output)
    temp = target.with_suffix('.tmp')
    temp.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    os.replace(temp, target)
    print(json.dumps(result), flush=True)
