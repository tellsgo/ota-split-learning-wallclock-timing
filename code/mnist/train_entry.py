#!/usr/bin/env python3
"""Re-run one prescribed MNIST physical arm; datasets downloaded to SCIS_MNIST_WORK."""
import argparse, inspect, os, sys
from pathlib import Path
p=argparse.ArgumentParser(); p.add_argument('--seed',type=int,default=73171001);p.add_argument('--distance',type=float,default=.59);p.add_argument('--steps',type=int);p.add_argument('--preflight',action='store_true');args=p.parse_args()
root=Path(os.environ.get('SCIS_MNIST_WORK','/tmp/scis_mnist_work'));os.environ['SCIS_MNIST_WORK']=str(root)
for d in ('data','logs','tmp','checkpoints','results'): (root/d).mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(Path(__file__).resolve().parent/'src'))
import experiment as exp
exp.ENCODER_LR=.1
source=inspect.getsource(exp.train_a).replace('eo=torch.optim.Adam(enc.parameters(),lr=.01)','eo=torch.optim.SGD(enc.parameters(),lr=ENCODER_LR)').replace('ro=torch.optim.Adam(rx.parameters(),lr=.03)','ro=torch.optim.Adam(rx.parameters(),lr=.003)').replace("post=S.post(a,m);rho=float(j0(2*np.pi*d))","rho=float(j0(2*np.pi*d));post=1.0 if m=='raw' or rho>=0 else -1.0")
exec(compile(source,'<physical_train>','exec'),exp.__dict__)
data=exp.dataset()
if args.preflight:
 import resource
 exp.new_models(args.seed); print('preflight peak RSS bytes',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss); sys.exit(0)
steps=args.steps or round(2016*.6098/args.distance);exp.PHYSICAL=steps*32
r=exp.train_a(args.seed,args.distance,'oracle',.1,data,'entry')
import resource
print('peak RSS bytes',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
print('steps',steps,'first_loss',r['trace'][0]['ce'],'last_loss',r['trace'][-1]['ce'],'test_ce',r['service']['ce'],flush=True)
