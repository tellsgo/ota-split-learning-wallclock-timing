import json
import time
from pathlib import Path

import experiment as exp

exp.unit_checks()
data = exp.dataset()
runner = exp.Runner()
levels = []
for noise in (0.1, 0.025):
    rows = [runner.a(seed, 0.0, 'csi', noise, data, stage='gate') for seed in exp.GATE]
    passed = all(row['service']['accuracy'] >= .85 and row['train_evaluation']['accuracy'] >= .85 for row in rows)
    levels.append({'noise_variance': noise, 'passed': passed, 'rows': rows})
    if passed:
        break
decision = {'passed': passed, 'selected_noise_variance': noise, 'levels': levels, 'completed_unix': time.time()}
exp.dump(Path(exp.R) / 'results/GATE_DECISION.json', decision)
print(json.dumps({'gate_passed': passed, 'levels': [{'noise_variance': level['noise_variance'], 'passed': level['passed'], 'accuracies': [row['service']['accuracy'] for row in level['rows']]} for level in levels]}), flush=True)
