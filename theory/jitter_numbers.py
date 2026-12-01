# B: timing error around the send displacement. Mean factor m = E[rho(d1+eps)], second moment s2 = E[rho^2].
# Jitter eps ~ N(0, sigma^2) versus fixed bias b (toward the first zero, i.e. b<0, and away, b>0).
import numpy as np
from scipy.special import j0
d1=0.609834946; z1=0.38273987
x,w=np.polynomial.hermite_e.hermegauss(200)
def jit(s, d=d1):
    r=j0(2*np.pi*(d+s*x)); m=np.sum(w*r)/np.sum(w); s2=np.sum(w*r*r)/np.sum(w); return m,s2
print("rho(d1)=",j0(2*np.pi*d1))
print(" mag | jitter m, kappa_eff | bias-toward-zero rho, kappa | bias-away rho, kappa")
for a in [0.05,0.1,0.15,0.2,0.227,0.3]:
    m,s2=jit(a); ke=m*m/(1-s2+ (s2-m*m))  # a^2/(1-a^2) form uses a=|m|; variance term uses s2: V/a^2 analog -> report m^2/(1-m^2) and s2
    rb=j0(2*np.pi*(d1-a)); ra=j0(2*np.pi*(d1+a))
    print(f"{a:5.3f} | {m:+.4f} {m*m/(1-m*m):.4f} (E rho^2={s2:.4f}) | {rb:+.4f} {rb*rb/(1-rb*rb):.4f} | {ra:+.4f} {ra*ra/(1-ra*ra):.4f}")
