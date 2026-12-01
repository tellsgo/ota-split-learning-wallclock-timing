import concurrent.futures
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GRID = [.25, .28, .30, .32, .35, .40, .59, .61, 1.11]
JOBS = [(seed, distance, mode) for mode in ('sync', 'pipeline') for distance in GRID for seed in range(73172001, 73172009)]
OUT = ROOT / 'results' / 'e3'


def execute(job):
    seed, distance, mode = job
    output = OUT / f'{seed}_{distance:.2f}_{mode}.json'
    if not output.exists():
        subprocess.run([sys.executable, str(ROOT / 'code/scis3/e3.py'), '--seed', str(seed), '--d', str(distance), '--mode', mode, '--output', str(output)], check=True, stdout=subprocess.DEVNULL)
    record = json.loads(output.read_text())
    assert (record['seed'], record['d'], record['mode']) == job
    if record['peak_rss_kib'] * 1024 * 8 >= 16 * 1024**3:
        raise RuntimeError('RSS budget exceeded')
    return record


if __name__ == '__main__':
    for variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[variable] = '1'
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
    OUT.mkdir(parents=True, exist_ok=True)
    assert json.loads((OUT / 'validation.json').read_text())['passed']
    print('pilot', json.dumps(execute(JOBS[0])), flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        for number, _ in enumerate(pool.map(execute, JOBS[1:]), 2):
            if number % 8 == 0 or number == len(JOBS):
                print(f'{number}/{len(JOBS)}', flush=True)
