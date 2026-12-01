# Numbers for Corollary A (isotropic J0): Phi(d) = (do + d)(c + 1/kappa(d)), kappa = J0^2/(1-J0^2)
import numpy as np
from scipy.special import j0
from scipy.optimize import minimize_scalar, brentq
kap=lambda d: j0(2*np.pi*d)**2/(1-j0(2*np.pi*d)**2)
z1,z2=brentq(lambda d:j0(2*np.pi*d),0.3,0.45),brentq(lambda d:j0(2*np.pi*d),0.8,0.95)
def lobe1_min(c,do):
    r=minimize_scalar(lambda d:(do+d)*(c+1/kap(d)),bounds=(z1+1e-6,z2-1e-6),method='bounded',options={'xatol':1e-8})
    return r.x,r.fun
print(f"zeros {z1:.5f} {z2:.5f}; kappa(d1=0.6098)={kap(0.6098):.4f}; kappa(1.1166)={kap(1.1166):.4f}")
print("c, do, d*, Phi*, wait threshold t (wait iff t < d0 < z1 ... and every d0 in (z1,d*))")
for do in [0.0,0.1,0.3]:
    for c in [0.0,0.25,0.5,1.0,2.0,5.0,10.0]:
        ds,ph=lobe1_min(c,do)
        f=lambda d:(do+d)*(c+1/kap(d))-ph
        t=brentq(f,1e-4,z1-1e-6) if f(1e-4)<0 else 0.0
        print(f"{c:5.2f} {do:4.2f} {ds:.4f} {ph:8.4f} {t:.4f}")
# Pipelined leading term: maximize kappa over d>=d0 within first negative lobe -> extremum
r=minimize_scalar(lambda d:-kap(d),bounds=(z1+1e-6,z2-1e-6),method='bounded',options={'xatol':1e-9}); print("argmax kappa lobe1",r.x,-r.fun)
t=brentq(lambda d:kap(d)-(-r.fun),0.01,z1); print("pipelined: kappa(d0)<kappa(d1) iff d0 >",t)
