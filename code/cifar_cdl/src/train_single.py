import argparse
import json
import math
import os
import time
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import numpy as np
import torch
import torch.nn.functional as F
from cdl_correlation import rho as cdl_rho, first_later_maximum
from base import Device, Receiver, augment, cifar
from common import tseed

ROOT = Path(__file__).resolve().parents[1]
DISTANCE = {'A': .418, 'C': .603, 'D': first_later_maximum(), 'E': .603}
NREF = 40 * 390


class OTA(torch.autograd.Function):
    @staticmethod
    def forward(ctx, signal, forward, reverse, noise, correction, ideal):
        ctx.save_for_backward(forward, reverse, noise)
        ctx.correction = correction
        ctx.ideal = ideal
        return signal @ forward.T

    @staticmethod
    def backward(ctx, grad):
        forward, reverse, noise = ctx.saved_tensors
        if ctx.ideal:
            returned = grad @ forward.conj()
        else:
            sent = grad * ctx.correction
            magnitude = sent.flatten(1).norm(dim=1).clamp_min(1e-30)[:, None, None]
            returned = ((sent / magnitude) @ reverse.conj() + noise) * magnitude
        return returned, None, None, None, None, None


def mmse(channel, received):
    hermitian = channel.conj().T
    matrix = torch.linalg.solve(hermitian @ channel + .01 * torch.eye(4, device=channel.device, dtype=channel.dtype), hermitian)
    return received @ matrix.T


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--arm', choices=list(DISTANCE) + ['F'], required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(tseed(args.seed, 'init'))
    device = args.device
    data_root = Path(os.environ.get('SCIS_CIFAR_DATA', str(ROOT / 'data')))
    if not (data_root / 'cifar10.npz').exists():
        from torchvision.datasets import CIFAR10
        data_root.mkdir(parents=True, exist_ok=True)
        train = CIFAR10(root=str(data_root), train=True, download=True)
        test = CIFAR10(root=str(data_root), train=False, download=True)
        np.savez(data_root / 'cifar10.npz', train_x=train.data.transpose(0,3,1,2), train_y=np.asarray(train.targets), test_x=test.data.transpose(0,3,1,2), test_y=np.asarray(test.targets))
    data = cifar(str(data_root))
    train_x, train_y, test_x, test_y = (torch.tensor(value, device=device) for value in data)
    transmitter = Device().to(device).to(memory_format=torch.channels_last)
    receiver = Receiver().to(device)
    parameters = list(transmitter.parameters()) + list(receiver.parameters())
    optimizer = torch.optim.SGD(parameters, lr=.05, momentum=.9, weight_decay=.0005)
    distance = DISTANCE.get(args.arm)
    rho = cdl_rho(distance) if distance is not None else None
    correction = rho / abs(rho) if rho is not None and args.arm != 'E' else 1
    steps = 390 if args.smoke else NREF if args.arm == 'F' else round(NREF * .6028 / distance)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=.05, total_steps=steps, pct_start=.15)
    def generator(role):
        result = torch.Generator(device=device)
        result.manual_seed(tseed(args.seed, role))
        return result
    batch_rng, aug_rng, forward_rng, innovation_rng, forward_noise_rng, back_noise_rng = [generator(role) for role in ('batches', 'aug', 'channel', 'innovation', 'fnoise', 'bnoise')]
    def cn(shape, std, rng):
        return torch.complex(torch.randn(shape, device=device, generator=rng), torch.randn(shape, device=device, generator=rng)) * (std / math.sqrt(2))
    test_channel_rng = generator('test_channel')
    test_channels = cn((20, 1, 4), 1, test_channel_rng)
    def evaluate():
        transmitter.eval()
        receiver.eval()
        noise_rng = generator('test_noise')
        correct = 0
        ce = 0.0
        with torch.no_grad():
            for index in range(20):
                start = index * 500
                channel = test_channels[index]
                signal = transmitter(test_x[start:start + 500])
                received = signal @ channel.T + cn((500, 8, 1), .1, noise_rng)
                logits = receiver(mmse(channel, received))
                labels = test_y[start:start + 500]
                correct += (logits.argmax(1) == labels).sum().item()
                ce += F.cross_entropy(logits, labels, reduction='sum').item()
        transmitter.train()
        receiver.train()
        return correct / 10000, ce / 10000
    target = ROOT / 'results' / ('smoke' if args.smoke else 'main')
    target.mkdir(parents=True, exist_ok=True)
    name = f'{args.arm}_{args.seed}'
    records = []
    started = time.time()
    for step in range(steps):
        if step % 390 == 0:
            permutation = torch.randperm(50000, generator=batch_rng, device=device)
        index = (step % 390) * 128
        indices = permutation[index:index + 128]
        features = augment(train_x[indices], aug_rng).contiguous(memory_format=torch.channels_last)
        channel = cn((1, 4), 1, forward_rng)
        innovation = cn((1, 4), 1, innovation_rng)
        reverse = channel if rho is None else rho * channel + math.sqrt(max(0, 1 - abs(rho) ** 2)) * innovation
        backward_noise = cn((128, 8, 4), .03, back_noise_rng)
        signal = transmitter(features)
        received = OTA.apply(signal, channel, reverse, backward_noise, correction, args.arm == 'F') + cn((128, 8, 1), .1, forward_noise_rng)
        loss = F.cross_entropy(receiver(mmse(channel, received)), train_y[indices])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        schedule.step()
        if (step + 1) % 390 == 0 or step + 1 == steps:
            accuracy, ce = evaluate()
            row = {'updates': step + 1, 'test_accuracy': accuracy, 'test_ce': ce, 'wall_s': time.time() - started}
            records.append(row)
            print(json.dumps(row), flush=True)
            assert all(torch.isfinite(param).all() for param in parameters)
            (target / f'{name}.partial.json').write_text(json.dumps(records, indent=2))
    result = {'arm': args.arm, 'seed': args.seed, 'd': distance, 'rho': [rho.real, rho.imag] if rho is not None else None, 'correction': [complex(correction).real, complex(correction).imag], 'steps': steps, 'seconds': time.time() - started, 'peak_allocated_bytes': torch.cuda.max_memory_allocated() if device == 'cuda' else None, 'epochs': records}
    torch.save({'transmitter': transmitter.state_dict(), 'receiver': receiver.state_dict()}, target / f'{name}.pt')
    (target / f'{name}.json').write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
