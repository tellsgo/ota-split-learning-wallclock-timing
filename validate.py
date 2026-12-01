from pathlib import Path
import json
import numpy as np
from scipy.special import jn_zeros
from scipy.optimize import minimize_scalar, brentq
from scipy.special import j0
P=Path(__file__).resolve().parent
z=jn_zeros(0,2)/(2*np.pi)
def phi(d,c,o):
 r=j0(2*np.pi*d)**2
 return (o+d)*(c+1/r-1)
expected={0:([.592,.595,.598],[.298,.294,.288]),1:([.589,.592,.596],[.301,.297,.290]),2:([.585,.589,.594],[.304,.299,.293]),10:([.561,.568,.577],[.317,.312,.305])}
for c,(ds,ts) in expected.items():
 for i,o in enumerate([0,.1,.3]):
  x=minimize_scalar(lambda d:phi(d,c,o),bounds=(z[0]+1e-7,z[1]-1e-7),method='bounded').x
  t=brentq(lambda d:phi(d,c,o)-phi(x,c,o),1e-5,z[0]-1e-7)
  assert abs(x-ds[i])<.0005 and abs(t-ts[i])<.0005,(c,o,x,t)
print('PASS Table 1: 24 values')
assert abs(z[0]-.38274)<.000005
print('PASS first zero:',z[0])
for name in ('cifar_iso','cifar_cdl'):
 for arm in 'ACDEF':
  rows=[json.loads((P/'figures/data'/name/f'{arm}_{seed}.json').read_text())['epochs'][-1] for seed in range(51024101,51024105)]
  print(name,arm,'accuracy',round(100*np.mean([r['test_accuracy'] for r in rows]),4),'CE',round(np.mean([r['test_ce'] for r in rows]),6))
iso=[json.loads((P/'figures/data/cifar_iso'/f'{arm}_{seed}.json').read_text())['epochs'][-1]['test_accuracy']*100 for arm in 'CA' for seed in range(51024101,51024105)]
assert round(np.mean(iso[:4]),1)==91.0 and round(np.mean(iso[4:]),1)==14.9
print('PASS Figure 5 isotropic wait and send-at-once accuracy')
allwins=0
for name in ('cifar_iso','cifar_cdl'):
 c=[json.loads((P/'figures/data'/name/f'C_{s}.json').read_text())['epochs'][-1]['test_accuracy'] for s in range(51024101,51024105)]
 g=[json.loads((P/'results/extremum'/name/f'G_{s}.json').read_text())['epochs'][-1]['test_accuracy'] for s in range(51024101,51024105)]
 allwins+=sum(a>b for a,b in zip(c,g))
m=json.loads((P/'figures/data/mnist/M_RESULTS.json').read_text())['comparisons']
c=next(x['rows'] for x in m if x['distance']==.59 and x['mode']=='oracle')
g=json.loads((P/'results/extremum/mnist/extremum_results.json').read_text())['G']
allwins+=sum(a['service']['accuracy']>b['service']['accuracy'] for a,b in zip(c,g))
assert allwins==10, allwins
print('PASS Figure 5: wait beats extremum in 10 of 12 paired runs')
