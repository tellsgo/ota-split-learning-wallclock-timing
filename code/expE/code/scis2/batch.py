import concurrent.futures
import os
import subprocess
import sys
from pathlib import Path

from run import GRID, ROOT, SEEDS

os.environ['PYTHONPYCACHEPREFIX'] = '/tmp/scis2-pycache'
jobs = []
for kind, values in [('reference', [0]), ('zero', [0]), ('jitter', [.05, .10, .15, .20, .25]),
                     ('bias', [-.25, -.20, -.15, -.10, -.05, .05, .10, .15, .20, .25])]:
    for value in values:
        for seed in SEEDS:
            name = f'{kind}_{seed}.json' if kind in ('reference', 'zero') else f'{kind}_{value:.2f}_{seed}.json'
            jobs.append((kind, value, 1, seed, ROOT / 'results' / name))
for users in (1, 4, 8, 2):
    for value in GRID:
        for seed in SEEDS:
            jobs.append(('multi', value, users, seed, ROOT / 'results' / f'multi_{users}_{value:.2f}_{seed}.json'))


def execute(job):
    kind, value, users, seed, output = job
    if output.exists():
        return output
    cmd = [sys.executable, str(ROOT / 'code/scis2/run.py'), '--kind', kind, '--value', str(value), '--users', str(users), '--seed', str(seed), '--output', str(output)]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    return output


if __name__ == '__main__':
    import json
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for number, path in enumerate(pool.map(execute, jobs), 1):
            result = json.loads(path.read_text())
            if result['peak_rss_bytes'] * 4 > 3_500_000_000:
                raise RuntimeError(f'Memory guard exceeded: {path}')
            if number % 32 == 0 or number == len(jobs):
                print(f'{number}/{len(jobs)} complete', flush=True)
