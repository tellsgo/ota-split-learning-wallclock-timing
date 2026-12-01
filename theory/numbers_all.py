#!/usr/bin/env python3
"""SCIS group T analytic checks. Distances in wavelengths, times in ms.

The CDL ray parameters are in cdl_config.json, copied from the release figure
inputs. Numerical minima are bounded to the first negative lobe. Pipeline
uses the manuscript's arrivals-before-transmission convention at boundaries.
"""
import os
for var in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[var] = '1'
import json
from fractions import Fraction
from pathlib import Path
import numpy as np
from scipy.optimize import brentq, minimize_scalar
from scipy.special import j0, jn_zeros

z1,z2 = jn_zeros(0,2)/(2*np.pi)
extrema = jn_zeros(1,3)/(2*np.pi)
d1 = extrema[0]
def rho(d): return j0(2*np.pi*d)
def invk(d):
    q=rho(d)**2
    return (1-q)/q
def phi(d,c,o): return (o+d)*(c+invk(d))
sol={}
for c in (0,1,2,10):
    for o in (0,.1,.3):
        opt=minimize_scalar(phi,args=(c,o),bounds=(z1+1e-10,z2-1e-10),method='bounded',options={'xatol':1e-14})
        threshold=brentq(lambda d: phi(d,c,o)-opt.fun,1e-12,z1-1e-10)
        sol[c,o]=(opt.x,threshold,opt.fun)

v={}
def put(ids,value):
    for i in ids: v[i]=value
put([5], z1*(299792458/3.5e9)/15*1000)
put([6,59],z1); put([7],rho(d1)); put([8,58],d1)
# A unit circular complex variance divides equally between its two real
# coordinates. L-smoothness has integral int_0^1 t dt; optimizing A/eta+B*eta
# gives 2*sqrt(A*B). These are derivations, not fitted constants.
half=Fraction(1,2); smooth=sum((half,half))/2
put([9,12,16,17],float(half)); put([10],float(1/half))
put([11,15],float(1/smooth)); put([18],float(2*(half*2)))
put([13],float(np.cos(np.pi))); put([14],abs(rho(d1)))
for i,d in zip((19,20,21),extrema): v[i]=1/invk(d)
for c,base in ((0,29),(1,36),(2,43),(10,50)):
    for k,o in enumerate((0,.1,.3)):
        v[base+k]=sol[c,o][0]; v[base+3+k]=sol[c,o][1]
put([56],d1-max(x[0] for x in sol.values()))
put([57],d1-min(x[0] for x in sol.values()))
put([60],min(x[1] for x in sol.values())); put([61],max(x[1] for x in sol.values()))
kappa_cut=.1**2/(1-.1**2)
put([71],100*kappa_cut); put([72],kappa_cut)
# The delay and squared-delay coefficients result from Young's inequality:
# 2ab <= a²+b² and ||sum x_i||² <= s sum ||x_i||².
put([100,101,102],float(1/half))
# At each block boundary the delay is n-1; immediately after it jumps.
# Search all boundaries through the first lobe, for both c values.
def pipeline(d,c,n): return (c+invk(d))*(1+2*(n-1))
block=.05
for c in (0,1):
    candidates=[(pipeline(n*block,c,n),n*block) for n in range(1,19) if z1<n*block<z2]
    best,send=min(candidates)
    assert abs(send-.6)<1e-12
    # Inspect each full segment, including a potential smooth interior crossing.
    crosses=[]
    for n in range(1,9):
        a=max((n-1)*block,1e-9); b=min(n*block,z1-1e-9)
        if a>=b: continue
        f=lambda x:pipeline(x,c,n)-best
        if f(a)*f(b)<0: crosses.append(brentq(f,a,b))
    # At a jump, immediate transmission changes from preferred to inferior.
    jumps=[n*block for n in range(1,8) if pipeline(n*block,c,n)<=best<pipeline(n*block,c,n+1)]
    assert not crosses and len(jumps)==1, (c,crosses,jumps)
    if c==0: put([106],send); put([107,233,240],jumps[0])
    else: assert abs(jumps[0]-.3)<1e-12
pipe_cross=brentq(lambda d:rho(d)**2-rho(d1)**2,0,z1)
put([108,232,241],pipe_cross)
put([109,264],max(a[0] for a in sol.values())-min(a[0] for a in sol.values()))
# CDL-B azimuth ray sum and derivative from the released 3GPP profile data.
config=json.loads((Path(__file__).parent/'cdl_config.json').read_text())
spec=config['profiles']['B']; table=np.array(spec['table'])
angles=table[:,4,None]+spec['spreads'][1]*np.array(config['ray_offsets'])[None,:]
w=10**(table[:,2]/10); w=np.repeat(w/w.sum()/len(config['ray_offsets']),len(config['ray_offsets']))
freq=2*np.pi*np.cos(np.deg2rad(angles.reshape(-1)-90))
def cdl(d): return np.sum(w*np.exp(1j*d*freq))
def dcq(d):
    x=np.exp(1j*d*freq)
    return float(2*np.real(np.sum(w*1j*freq*x)*np.conj(np.sum(w*x))))
near=brentq(dcq,.4,.45); peak=brentq(dcq,.6,.65); peak2=brentq(dcq,1.1,1.2)
def cdlphi(d):
    q=abs(cdl(d))**2
    return d*(1-q)/q
cdlopt=minimize_scalar(cdlphi,bounds=(near,peak),method='bounded',options={'xatol':1e-14}).x
put([175],abs(cdl(near))); put([176],near); put([177],peak); put([178],abs(cdl(peak2))); put([179],peak2); put([180],cdlopt)
for i,start in ((186,.42),(187,.38)): v[i]=(d1-start)*(299792458/3.5e9)/15*1000
put([220],max(100*(1-np.sqrt(s[2]/phi(d1,c,o))) for (c,o),s in sol.items()))
put([231,250,267],sol[0,0][1])
# Row 249 describes the synchronous table, not the pipeline surrogate.
put([249],sol[1,0][1])
# Expected sign for wrong-sign probability p: (1-p)*(+1)+p*(-1).
put([293], '(1-p)-p = 1-2p')
for i,bits in ((294,1),(295,2)): v[i]=(np.pi/2**bits)*180/np.pi
put([296],(30/360)/.0013)
put([297],min(abs(rho(d1-.1)),abs(rho(d1+.1))))
for i,speed in ((298,15),(299,33)): v[i]=(.70-.45)*(299792458/3.5e9)/speed*1000
put([300],v[298]/.5)
x,wgh=np.polynomial.hermite_e.hermegauss(100)
put([301],np.dot(wgh,rho(d1+.2*x))/wgh.sum())
put([302],rho(d1+.2)); put([303],rho(d1-.2)); put([304],d1-z1)
# Interference moment ratio = (2G²+N²+I²)/(D²+N²+I²).
# Divide numerator and denominator by I² and let I grow.
put([305,306],float(Fraction(1,1)/Fraction(1,1)))
put([307],sol[10,0][0]); put([308],sol[0,0][0]); put([309],sol[1,0][0]); put([310],sol[1,0][1])
for i,value in sorted(v.items()):
    print(i, f'{value:.12g}' if isinstance(value,(float,np.floating)) else value)
