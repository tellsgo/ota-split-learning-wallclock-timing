import argparse
import json
import math
import os
import resource
import sys
import time
from pathlib import Path

os.environ.update({key: '1' for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS')})
import numpy as np
from scipy.special import j0

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'code' / 'vendor_s'))
import communication as M

D1 = .60983
SEEDS = list(range(73172001, 73172009))
GRID = [.25, .30, .35, .40, .50, .55, .59, .61, .65, .70, 1.11]


def run(seed, kind, value, users):
    started = time.time()
    d = value if kind == 'multi' else (.38274 if kind == 'zero' else D1)
    updates = round(4032 * .6098 / d)
    rho_nominal = float(j0(2 * np.pi * d))
    correction = 1 if kind == 'zero' or rho_nominal >= 0 else -1
    links = []
    for index in range(users):
        link_seed = seed if index == 0 else int(np.random.SeedSequence([seed, 9000, index]).generate_state(1)[0])
        weights = np.zeros((8, 16))
        links.append(dict(seed=link_seed, z=M.norm(M.cn(M.rng(link_seed, 101), (8, 2, 4))),
                          weights=weights, bias=np.zeros(8), opt_weights=M.Adam(weights.shape), opt_bias=M.Adam((8,)),
                          label_rng=M.rng(link_seed, 105), forward_rng=M.rng(link_seed, 103),
                          innovation_rng=M.rng(link_seed, 203), noise_rng=M.rng(link_seed, 104),
                          reverse_rng=M.rng(link_seed, 204)))
    jitter_rng = M.rng(seed, 600)
    cross_rng = M.rng(seed, 601)
    rho_sum = 0.
    redraws = 0
    for step in range(updates):
        if kind == 'jitter':
            displacement = D1 + jitter_rng.normal(0, value)
            while displacement <= .01:
                redraws += 1
                displacement = D1 + jitter_rng.normal(0, value)
            rho = float(j0(2 * np.pi * displacement))
        elif kind == 'bias':
            rho = float(j0(2 * np.pi * (D1 + value)))
        else:
            rho = rho_nominal
        rho_sum += rho
        signals = []
        for link in links:
            labels = link['label_rng'].permutation(np.repeat(np.arange(8), 4))
            forward = M.cn(link['forward_rng'], (32, 1, 2))
            reverse = rho * forward + np.sqrt(max(0, 1 - rho * rho)) * M.cn(link['innovation_rng'], (32, 1, 2))
            noise = np.sqrt(.1) * M.cn(link['noise_rng'], (32, 1, 4))
            reverse_noise = .03 * M.cn(link['reverse_rng'], (32, 2, 4))
            selected = link['z'][labels]
            received = np.einsum('bri,bit->brt', forward, M.norm(selected)) + noise
            features = M.features(received)
            _, probabilities, _ = M.decode(features, link['weights'], link['bias'], labels)
            back = M.backward(received, link['weights'], probabilities)
            amplitude = np.sqrt(np.sum(abs(back) ** 2, axis=1))
            signals.append(back / np.maximum(amplitude[:, None, :], 1e-30))
            gain, _ = M.qnorm(amplitude)
            link.update(labels=labels, selected=selected, reverse=reverse, reverse_noise=reverse_noise, gain=gain,
                        grad_weights=M.emat(probabilities.T, features) / 32 + .0002 * link['weights'],
                        grad_bias=probabilities.mean(axis=0))
        for index, link in enumerate(links):
            returned = np.einsum('bri,brt->bit', link['reverse'].conj(), signals[index]) + link['reverse_noise']
            for other in range(users):
                if other != index:
                    cross = M.cn(cross_rng, (32, 1, 2))
                    returned += np.einsum('bri,brt->bit', cross.conj(), signals[other])
            returned *= link['gain'][:, None, :] * correction
            gradient = M.pull(link['selected'], returned)
            full = np.zeros_like(link['z'])
            np.add.at(full, link['labels'], gradient / 32)
            candidate = link['z'] - .1 * full
            tiny = np.sum(abs(candidate) ** 2, axis=1, keepdims=True) < 1e-24
            link['z'] = np.where(tiny, link['z'], M.norm(candidate))
            link['weights'] = np.clip(link['opt_weights'].step(link['weights'], link['grad_weights'], .03), -5, 5)
            link['bias'] = np.clip(link['opt_bias'].step(link['bias'], link['grad_bias'], .03), -5, 5)
    outcomes = []
    for link in links:
        assert np.isfinite(link['z']).all() and np.isfinite(link['weights']).all()
        forward = M.cn(M.rng(link['seed'], 107), (8192, 1, 2))
        noise = np.sqrt(.1) * M.cn(M.rng(link['seed'], 109), (8192, 1, 4))
        outcome = M.evaluate(link['z'], link['weights'], link['bias'], forward, noise, np.tile(np.arange(8), 1024))
        outcomes.append(dict(seed=link['seed'], ce=outcome['ce'], accuracy=1-outcome['bler']))
    return dict(seed=seed, kind=kind, value=value, users=users, d=d, updates=updates, correction=correction,
                mean_rho=rho_sum/updates, redraws=redraws, links=outcomes,
                ce=float(np.mean([outcome['ce'] for outcome in outcomes])),
                accuracy=float(np.mean([outcome['accuracy'] for outcome in outcomes])),
                seconds=time.time()-started, peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--kind', choices=['reference', 'zero', 'jitter', 'bias', 'multi'], required=True)
    parser.add_argument('--value', type=float, default=0)
    parser.add_argument('--users', type=int, default=1)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = run(args.seed, args.kind, args.value, args.users)
    temp = args.output.with_suffix('.tmp')
    temp.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    os.replace(temp, args.output)
    print(json.dumps(result), flush=True)
