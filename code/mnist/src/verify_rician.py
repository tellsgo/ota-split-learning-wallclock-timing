from experiment import *
rows=[]
for K in [0,1,3,10]:
 for d in NEAR+REF+[D1]:
  g=bgeo(K,d);f,b=rician_channels(g,rng(73179901,10),100000)
  corr=np.mean(b*f.conj());powerf=float(np.mean(abs(f)**2));powerb=float(np.mean(abs(b)**2));error=abs(corr-g['alpha'])
  assert error<.015 and abs(powerf-1)<.015 and abs(powerb-1)<.015
  rows.append({'K':K,'d':d,'estimated_trace_crosscov':pack(corr),'analytic':pack(g['alpha']),'absolute_error':error,'forward_power':powerf,'backward_power':powerb})
g=bgeo(0,.55);f,b=rician_channels(g,rng(23,1),128);fs,bs=S.channels(S.geo('isotropic',.55,nr=1),rng(23,1),128)
e=float(max(np.max(abs(f-fs)),np.max(abs(b-bs))));assert e<1e-12
dump(R/'results/B_channel_verification.json',{'K0_max_error_vs_S':e,'rows':rows});print('Rician verification passed',e)
