import inspect
import json
import time

import numpy as np
import experiment as exp

source = inspect.getsource(exp.train_a)
old_optimizer = "eo=torch.optim.Adam(enc.parameters(),lr=.01)"
old_phase = "post=S.post(a,m);rho=float(j0(2*np.pi*d))"
assert source.count(old_optimizer) == 1 and source.count(old_phase) == 1
source = source.replace(old_optimizer, "eo=torch.optim.SGD(enc.parameters(),lr=ENCODER_LR)")
source = source.replace(old_phase, "rho=float(j0(2*np.pi*d));post=1.0 if m=='raw' or rho>=0 else -1.0")
exec(compile(source, '<physical_train>', 'exec'), exp.__dict__)

gate = json.loads((exp.R / 'results/GATE_DECISION.json').read_text())
assert gate['passed']
noise = gate['selected_noise_variance']
data = exp.dataset()
runner = exp.Runner()

def run(seed, distance, mode, learning_rate, stage):
    updates = round(2016 * .6098 / distance)
    exp.PHYSICAL = updates * 32
    exp.ENCODER_LR = learning_rate
    tag = f'M_{stage}_s{seed}_d{distance:.4f}_{mode}_lr{learning_rate}'
    return runner.a(seed, distance, mode, noise, data, stage=stage + f'_lr{learning_rate}')

tuning = []
for learning_rate in (.003, .01, .03, .1):
    rows = [run(seed, .6098, 'oracle', learning_rate, 'tune') for seed in exp.GATE]
    tuning.append({'lr': learning_rate, 'mean_test_ce': float(np.mean([row['service']['ce'] for row in rows])), 'rows': rows})
best = min(tuning, key=lambda entry: (entry['mean_test_ce'], entry['lr']))['lr']
exp.dump(exp.R / 'results/M_TUNING.json', {'selected_lr': best, 'candidates': tuning, 'completed_unix': time.time()})

comparisons = []
for distance, mode in ((.40, 'oracle'), (.59, 'oracle'), (1.11, 'oracle'), (.59, 'raw')):
    rows = [run(seed, distance, mode, best, 'confirm') for seed in range(73171001, 73171005)]
    comparisons.append({'distance': distance, 'mode': mode, 'lr': best, 'updates': round(2016 * .6098 / distance), 'mean_test_ce': float(np.mean([row['service']['ce'] for row in rows])), 'rows': rows})
exp.dump(exp.R / 'results/M_RESULTS.json', {'selected_lr': best, 'comparisons': comparisons, 'completed_unix': time.time()})
print(json.dumps({'selected_lr': best, 'comparisons': [{'distance': item['distance'], 'mode': item['mode'], 'mean_test_ce': item['mean_test_ce']} for item in comparisons]}), flush=True)
