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
sys.path.insert(0, str(ROOT / 'code' / 'frozentx_control' / 'src'))
import frozen_tx as control
import communication as M


def receiver(seed):
    data = control.make_data(seed)
    weights = np.zeros((8, 16))
    bias = np.zeros(8)
    opt_weights, opt_bias = M.Adam(weights.shape), M.Adam(bias.shape)
    for start in range(0, 4032, 32):
        sl = slice(start, start + 32)
        labels = data['train_labels'][sl]
        output = np.einsum('bri,bit->brt', data['train_channel'][sl], M.norm(data['z0'][labels])) + data['train_noise'][sl]
        features = M.features(output)
        _, probabilities, _ = M.decode(features, weights, bias, labels)
        grad_weights = M.emat(probabilities.T, features) / 32 + .0002 * weights
        grad_bias = probabilities.mean(axis=0)
        weights = np.clip(opt_weights.step(weights, grad_weights, .03), -5, 5)
        bias = np.clip(opt_bias.step(bias, grad_bias, .03), -5, 5)
    assert opt_weights.t == opt_bias.t == 126
    return data['z0'], weights, bias


def estimate(z, weights, bias, generator, sample_size=2048):
    estimates = []
    losses = []
    for _ in range(2):
        labels = np.tile(np.arange(8), sample_size // 8)
        forward = M.cn(generator, (sample_size, 1, 2))
        noise = np.sqrt(.1) * M.cn(generator, (sample_size, 1, 4))
        selected = z[labels]
        output = np.einsum('bri,bit->brt', forward, M.norm(selected)) + noise
        loss, probabilities, _ = M.decode(M.features(output), weights, bias, labels)
        back = M.backward(output, weights, probabilities)
        gradient = M.pull(selected, np.einsum('bri,brt->bit', forward.conj(), back))
        full = np.zeros_like(z)
        np.add.at(full, labels, gradient / sample_size)
        estimates.append(full)
        losses.append(float(loss.mean()))
    return float(np.mean(losses)), float(np.vdot(estimates[0], estimates[1]).real)


def run(seed, d, mode):
    started = time.time()
    M.C.update(nr=1, messages=8, forward_noise_variance=.1)
    z, weights, bias = receiver(seed)
    rho = float(j0(2 * np.pi * d))
    correction = 1 if rho >= 0 else -1
    updates = round(4032 * .6098 / d) if mode == 'sync' else 4032
    delay = max(0, math.ceil(d / .05 - 1e-12) - 1) if mode == 'pipeline' else 0
    label_rng, forward_rng, innovation_rng = (M.rng(seed, stream) for stream in (105, 103, 203))
    noise_rng, reverse_rng, diagnostic_rng = (M.rng(seed, stream) for stream in (104, 204, 901))
    pending = deque()
    trace = []
    checkpoints = {round(updates * fraction / 10) for fraction in range(1, 11)}
    for step in range(updates + delay):
        if step < updates:
            labels = label_rng.permutation(np.repeat(np.arange(8), 4))
            forward = M.cn(forward_rng, (32, 1, 2))
            reverse = rho * forward + np.sqrt(max(0, 1 - rho * rho)) * M.cn(innovation_rng, (32, 1, 2))
            noise = np.sqrt(.1) * M.cn(noise_rng, (32, 1, 4))
            reverse_noise = .03 * M.cn(reverse_rng, (32, 2, 4))
            selected = z[labels]
            output = np.einsum('bri,bit->brt', forward, M.norm(selected)) + noise
            loss, probabilities, _ = M.decode(M.features(output), weights, bias, labels)
            back = M.backward(output, weights, probabilities)
            amplitude = np.sqrt(np.sum(abs(back) ** 2, axis=1))
            signal = back / np.maximum(amplitude[:, None, :], 1e-30)
            gain, _ = M.qnorm(amplitude)
            returned = (np.einsum('bri,brt->bit', reverse.conj(), signal) + reverse_noise) * gain[:, None, :] * correction
            gradient = M.pull(selected, returned)
            full = np.zeros_like(z)
            np.add.at(full, labels, gradient / 32)
            pending.append(full)
            if step + 1 in checkpoints:
                expected_loss, squared_norm = estimate(z, weights, bias, diagnostic_rng)
                trace.append(dict(update=step + 1, training_loss=float(loss.mean()), estimated_expected_loss=expected_loss, expected_gradient_squared_norm=squared_norm))
        if step >= delay:
            candidate = z - .1 * pending.popleft()
            tiny = np.sum(abs(candidate) ** 2, axis=1, keepdims=True) < 1e-24
            z = np.where(tiny, z, M.norm(candidate))
    assert not pending and np.isfinite(z).all()
    test_forward = M.cn(M.rng(seed, 107), (8192, 1, 2))
    test_noise = np.sqrt(.1) * M.cn(M.rng(seed, 109), (8192, 1, 4))
    final = M.evaluate(z, weights, bias, test_forward, test_noise, np.tile(np.arange(8), 1024))
    return dict(seed=seed, d=d, mode=mode, lr=.1, updates=updates, delay=delay, rho=rho, ce=final['ce'], accuracy=1-final['bler'], trace=trace, seconds=time.time()-started, peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--d', type=float, required=True)
    parser.add_argument('--mode', choices=['sync', 'pipeline'], required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    result = run(args.seed, args.d, args.mode)
    target = Path(args.output)
    temporary = target.with_suffix('.tmp')
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    os.replace(temporary, target)
