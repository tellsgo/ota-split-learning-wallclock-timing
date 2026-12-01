import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / 'cdl_config/cdl/config.json').read_text())
SPEC = CONFIG['profiles']['B']
TABLE = np.array(SPEC['table'])
ANGLES = TABLE[:, 4, None] + SPEC['spreads'][1] * np.array(CONFIG['ray_offsets'])[None, :]
POWER = 10 ** (TABLE[:, 2] / 10)
WEIGHTS = np.repeat(POWER / POWER.sum() / 20, 20)
FREQUENCY = 2 * np.pi * np.cos(np.deg2rad(ANGLES.reshape(-1) - 90))


def rho(distance):
    return complex(np.sum(WEIGHTS * np.exp(1j * distance * FREQUENCY)))


def dq(distance):
    exponential = np.exp(1j * distance * FREQUENCY)
    return float(2 * np.real(np.sum(WEIGHTS * 1j * FREQUENCY * exponential) * np.conj(np.sum(WEIGHTS * exponential))))


def extrema(start, stop):
    grid = np.linspace(start, stop, round((stop - start) * 2000) + 1)
    values = [dq(distance) for distance in grid]
    return [brentq(dq, left, right, xtol=1e-13) for left, right, left_value, right_value in zip(grid[:-1], grid[1:], values[:-1], values[1:]) if left_value * right_value < 0]


def first_later_maximum():
    return next(distance for distance in extrema(1, 3) if dq(distance - 1e-6) > 0 and dq(distance + 1e-6) < 0)
