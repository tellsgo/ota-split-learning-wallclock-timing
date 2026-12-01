#!/usr/bin/env python3
"""Group L: recompute paper numbers from bundled simulation records and CDL model."""
import csv, json, math
from pathlib import Path
import numpy as np
from scipy.special import j0, jn_zeros
from scipy.optimize import brentq, minimize_scalar
R=Path(__file__).resolve().parents[1]; res=R/'results'
def emit(i,x): print(i, x)
def read(p): return json.loads(p.read_text())
def cf(folder,arm,s): return read(res/folder/f'{arm}_{s}.json')
for arm,ids in [('A',(1,213)),('C',(2,212))]:
 v=np.mean([cf('cifar',arm,s)['epochs'][-1]['test_accuracy'] for s in range(51024101,51024105)])*100
 for i in ids: emit(i,round(v,6))
a=cf('cifar','A',51024101)['steps']; c=cf('cifar','C',51024101)['steps']; d=cf('cifar','D',51024101)['steps']
emit(211,a/c); emit(214,d/c)
wins=0
for folder in ('cifar_iso','cifar_cdl'):
 for s in range(51024101,51024105):
  a=read(res/'extremum'/folder/f'C_{s}.json')['epochs'][-1]['test_accuracy']; b=read(res/'extremum'/folder/f'G_{s}.json')['epochs'][-1]['test_accuracy']; wins+=a>b
m=read(res/'extremum/mnist/M_RESULTS.json'); g=read(res/'extremum/mnist/extremum_results.json'); orig=next(x for x in m['comparisons'] if x['distance']==.59 and x['mode']=='oracle')['rows'];
# extrema file holds original replay and the four extremum runs
ext=next(v for v in g.values() if isinstance(v,list) and len(v)==4)
wins+=sum(a['service']['accuracy']>b['service']['accuracy'] for a,b in zip(orig,ext))
emit(215,wins); emit(216,12)
signs=[read(res/'expA'/f'sign_{s}_.40.json') for s in range(73172001,73172009)]; emit(229,sum(x['correction']*x['rho']<0 for x in signs)); emit(230,len(signs))
# Bootstrap from same seed indices across displacements, matching preregistration.
grid=np.array([.20,.25,.28,.30,.32,.35,.40]); boot=np.random.default_rng(73179999).integers(0,8,(20000,8))
def load(kind,mode,d,s):
 if kind=='E1': return read(res/'expE1'/f'{s}_{d:.2f}_{mode}.json')['ce']
 p=list((res/'expA').glob(f'{mode}_{s}_*.json')); p=[x for x in p if abs(float(x.stem.split('_')[-1])-d)<1e-9]; return read(p[0])['ce']
def cross(curves):
 curves=np.atleast_2d(curves); out=np.full(len(curves),np.nan)
 for j in range(len(grid)-1):
  m=np.isnan(out)&(curves[:,j]<=0)&(curves[:,j+1]>0); out[m]=grid[j]-curves[m,j]*(grid[j+1]-grid[j])/(curves[m,j+1]-curves[m,j])
 return out
def crossings(kind):
 vals=np.array([[load(kind,'sync',d,s) for d in grid] for s in range(73172001,73172009)]); ref=np.array([load(kind,'sync',.59,s) for s in range(73172001,73172009)]); diff=vals-ref[:,None]; return cross(diff.mean(0))[0],cross(diff[boot].mean(1))
p,bs=crossings('E1'); lo,hi=np.quantile(bs[np.isfinite(bs)],[.025,.975]); emit(236,p);emit(237,lo);emit(238,hi); emit(268,p); emit(239,crossings('A')[0])
def multi(u,d): return np.mean([read(res/'expBC'/f'multi_{u}_{d:.2f}_{s}.json')['ce'] for s in range(73172001,73172009)])
def multicross(u):
 g=[.25,.30,.35,.40]; v=[multi(u,d)-multi(u,.59) for d in g]
 return next(g[i]-v[i]*(g[i+1]-g[i])/(v[i+1]-v[i]) for i in range(len(g)-1) if v[i]<=0<v[i+1])
emit(244,multicross(1));emit(245,multicross(8))
mins=[min([.50,.55,.59,.61,.65,.70],key=lambda d:multi(u,d)) for u in (1,2,4,8)];emit(311,min(mins));emit(312,max(mins))
# CDL table contains minima, optima and interval endpoints computed from the ray model.
rows=list(csv.DictReader((res/'cdl/CDL_TABLE.csv').open())); unique=[r for r in rows if r['c']=='0'];
for i,cut in [(77,.05),(78,.10),(79,.15)]: emit(i,sum(float(r['min_abs_on_0_3'])<cut for r in unique))
emit(82,sum(r['near_zero_d']!='NA' for r in unique)); b=next(r for r in unique if r['profile']=='CDL-B' and r['theta_m_deg']=='90');
for i,k in [(86,'near_zero_d'),(87,'first_max_d'),(88,'opt_d'),(175,'near_zero_abs'),(176,'near_zero_d'),(177,'first_max_d'),(180,'opt_d')]:emit(i,float(b[k]))
a=next(r for r in unique if r['profile']=='CDL-A' and r['theta_m_deg']=='60'); emit(93,a['waiting_strict_intervals'].count('(')); no=[float(r['min_abs_on_0_3']) for r in unique if r['near_zero_d']=='NA']; emit(94,len(no));emit(97,min(no));emit(98,max(no))
import sys
sys.path.insert(0,str(R/'code/cifar_cdl/src')); import cdl_correlation as cdl
later=cdl.first_later_maximum(); emit(178,abs(cdl.rho(later))); emit(179,later)
for i,d in [(186,.42),(187,.38)]: emit(i,(.6098-d)*299792458/3.5e9/15*1000)
zero=jn_zeros(0,2)/(2*np.pi); extremum=jn_zeros(1,1)[0]/(2*np.pi)
def phi(d,c,o):
 q=j0(2*np.pi*d)**2; return (d+o)*(c+(1-q)/q)
improvements=[]
for c in (0,1,2,10):
 for o in (0,.1,.3):
  opt=minimize_scalar(phi,bounds=(zero[0]+1e-9,zero[1]-1e-9),args=(c,o),method='bounded'); improvements.append(100*(1-math.sqrt(opt.fun/phi(extremum,c,o))))
emit(220,max(improvements))
# Figure's E2 data are accuracy, whereas main text refers to CE; calculate CE closure at both near-zero points.
rows=list(csv.DictReader((res/'siso/E2_data.csv').open()))
def ce(d,method,pilot):
 v=[float(r['ce']) for r in rows if r['nr']=='1' and r['spectrum']=='isotropic' and float(r['d'])==d and r['method']==method and r['pilot_variant']==str(pilot)]; return np.mean(v)
for d in (.38,.40):
 x=ce(d,'phase',64); y=ce(d,'phase',1024); z=ce(d,'csi',0); emit('256_d'+str(d),100*(x-y)/(x-z))

near64=np.mean([ce(d,'phase',64) for d in (.38,.40)])
near1024=np.mean([ce(d,'phase',1024) for d in (.38,.40)])
delayed=np.mean([ce(d,'oracle',0) for d in (.55,.70)])
emit(256,100*(near64-near1024)/(near64-delayed))
