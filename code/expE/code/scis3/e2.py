import concurrent.futures
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'code' / 'scis'))
from run import GRID, SEEDS

OUT = ROOT / 'results' / 'e2'
OUT.mkdir(parents=True, exist_ok=True)
jobs = [(seed, displacement, lr) for lr in (.03, .1, .3) for displacement in GRID for seed in SEEDS]


def execute(job):
    seed, displacement, lr = job
    output = OUT / f'{seed}_{displacement:.2f}_{lr:.2f}.json'
    if output.exists():
        return
    command = [sys.executable, str(ROOT / 'code/scis/run.py'), '--seed', str(seed), '--d', str(displacement),
               '--mode', 'sync', '--lr', str(lr), '--output', str(output)]
    subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
    result = json.loads(output.read_text())
    if result['peak_rss_bytes'] * 1024 * 8 >= 16 * 1024**3:
        raise RuntimeError('RSS guard exceeded')


if __name__ == '__main__':
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
    for variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[variable] = '1'
    execute(jobs[0])
    print('pilot', (OUT / f'{jobs[0][0]}_{jobs[0][1]:.2f}_{jobs[0][2]:.2f}.json').read_text(), flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        for number, _ in enumerate(pool.map(execute, jobs[1:]), 2):
            if number % 16 == 0 or number == len(jobs):
                print(f'{number}/{len(jobs)}', flush=True)
