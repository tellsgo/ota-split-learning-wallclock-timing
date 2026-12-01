import numpy as np
from scipy.optimize import brentq, minimize_scalar
from scipy.special import j0, jn_zeros

zeros = jn_zeros(0, 2) / (2 * np.pi)
extrema = jn_zeros(1, 3) / (2 * np.pi)

def inverse_kappa(distance):
    value = j0(2 * np.pi * distance) ** 2
    return (1 - value) / value

def objective(distance, coefficient, overhead):
    return (overhead + distance) * (coefficient + inverse_kappa(distance))

print('zeros:', zeros)
for distance in extrema:
    print('extremum, J0, kappa:', distance, j0(2*np.pi*distance), 1/inverse_kappa(distance))
for coefficient in (0, 1, 2, 10):
    for overhead in (0, .1, .3):
        result = minimize_scalar(objective, bounds=(zeros[0]+1e-10, zeros[1]-1e-10),
                                 args=(coefficient, overhead), method='bounded',
                                 options={'xatol': 1e-14})
        threshold = brentq(lambda distance: objective(distance, coefficient, overhead)-result.fun,
                           0, zeros[0]-1e-10)
        print(f'c={coefficient:2} overhead={overhead:.1f} d*={result.x:.9f} t={threshold:.9f}')
threshold = brentq(lambda distance: j0(2*np.pi*distance)**2 - j0(2*np.pi*extrema[0])**2, 0, zeros[0])
print('pipeline threshold:', threshold)
