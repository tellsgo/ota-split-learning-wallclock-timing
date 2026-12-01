import json, math, os
os.environ.update({k:'1' for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS')})
import numpy as np
D2,G2=4/27,8/27
rhos=[0.28325876105702413,-0.402759395702553]
Ks=[[2019,1000],[1025,1000]]
etas=[[math.sqrt((1/3)/(k*(rho*rho*G2+(1-rho*rho)*D2/2))) for k,rho in zip(ks,rhos)] for ks in Ks]
vrng=np.random.default_rng(91917); m=1000000
h=(vrng.standard_normal(m)+1j*vrng.standard_normal(m))/math.sqrt(2)
e=(vrng.standard_normal(m)+1j*vrng.standard_normal(m))/math.sqrt(2)
x=1/math.sqrt(3); b=1-x*x; delta=h*x; g=(abs(h)**2)*x*b
verification={'samples':m,'E_g':float(g.mean()),'expected_E_g':x*b,'E_g2':float((g*g).mean()),'expected_E_g2':G2,'E_delta2_B2':float((abs(delta)**2*b*b).mean()),'expected_delta2_B2':D2,'E_abs_h2':float((abs(h)**2).mean()),'E_abs_h4':float((abs(h)**4).mean()),'channels':[]}
for rho in rhos:
 hr=rho*h+math.sqrt(1-rho*rho)*e
 gh=np.sign(rho)*np.real(np.conj(hr)*delta)*b
 verification['channels'].append({'rho':rho,'mean_ghat':float(gh.mean()),'expected_mean':abs(rho)*x*b,'mean_ghat2':float((gh*gh).mean()),'expected_second_moment':rho*rho*G2+(1-rho*rho)*D2/2})
with open('verification.json','w') as f: json.dump(verification,f,indent=2)
del h,e,hr,gh,g,delta

def bootstrap(a,b,seed):
 rng=np.random.default_rng(seed); n=len(a); chunks=[]
 for _ in range(100):
  idx=rng.integers(0,n,size=(100,n))
  chunks.append(np.stack((a[idx].mean(1),b[idx].mean(1),(a-b)[idx].mean(1)),axis=1))
 return np.quantile(np.concatenate(chunks),[.025,.975],axis=0).T

def batch(n,overhead,seed):
 rng=np.random.default_rng(seed); ks=Ks[overhead]; th=np.full((2,n),np.arctanh(1/math.sqrt(3))); q=np.zeros((2,n))
 for k in range(max(ks)):
  hf=(rng.standard_normal(n)+1j*rng.standard_normal(n))/math.sqrt(2)
  e=(rng.standard_normal(n)+1j*rng.standard_normal(n))/math.sqrt(2)
  for j in range(2):
   if k>=ks[j]: continue
   x=np.tanh(th[j]); b=1-x*x; q[j]+=(x*b)**2
   hr=rhos[j]*hf+math.sqrt(1-rhos[j]**2)*e
   grad=b*np.sign(rhos[j])*np.real(np.conj(hr)*hf*x)
   th[j]-=etas[overhead][j]*grad
 return q/np.array(ks)[:,None], .5*np.tanh(th)**2

allq=[[],[]]; allr=[[],[]]; done=0
for stage,target in enumerate([2000,4000,8000,16000,20000]):
 for o in range(2):
  q,r=batch(target-done,o,2026111800+stage*2+o); allq[o].append(q); allr[o].append(r)
 done=target; rows=[]; passed=[]
 for o in range(2):
  q=np.concatenate(allq[o],axis=1); r=np.concatenate(allr[o],axis=1); ci=bootstrap(q[0],q[1],42000+stage*10+o)
  means=q.mean(axis=1); diff=means[0]-means[1]; half=max(diff-ci[2,0],ci[2,1]-diff); threshold=.01*means.mean(); passed.append(bool(half<=threshold))
  rows.append({'overhead':[0,12][o],'n':done,'Q_mean':means.tolist(),'Q_ci':ci[:2].tolist(),'difference':float(diff),'difference_ci':ci[2].tolist(),'precision_halfwidth':float(half),'precision_target':float(threshold),'R_final_mean':r.mean(axis=1).tolist()})
 print(json.dumps({'stage':stage,'rows':rows,'precision_pass':passed}),flush=True)
 if all(passed) or target==20000: break
for o in range(2): np.savez_compressed(f'trajectories_overhead_{[0,12][o]}.npz',Q=np.concatenate(allq[o],axis=1),R_final=np.concatenate(allr[o],axis=1))
with open('results.json','w') as f: json.dump({'rows':rows,'precision_pass':passed,'etas':etas,'Ks':Ks},f,indent=2)
