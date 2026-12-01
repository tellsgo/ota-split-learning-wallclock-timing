"""Recalculate the 24 Table 1 entries from the bound, printing inventory IDs."""
import numpy as np
from scipy.optimize import brentq, minimize_scalar
from scipy.special import j0, jn_zeros
z0, z1 = jn_zeros(0, 2) / (2*np.pi)
def objective(d, c, overhead):
    rho2 = j0(2*np.pi*d)**2
    return (d+overhead)*(c+(1-rho2)/rho2)
for group, c in enumerate((0, 1, 2, 10)):
    opt, threshold = [], []
    for overhead in (0, .1, .3):
        result = minimize_scalar(objective, bounds=(z0+1e-10,z1-1e-10), args=(c,overhead), method='bounded', options={'xatol':1e-14})
        opt.append(result.x)
        threshold.append(brentq(lambda d: objective(d,c,overhead)-result.fun,0,z0-1e-10))
    for i, value in enumerate(opt+threshold):
        print(f'{29+group*7+i} {value:.9f}')
