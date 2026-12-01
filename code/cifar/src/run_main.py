import json
import os
import subprocess
import time
from pathlib import Path

root = Path(__file__).resolve().parents[1]
env = os.environ.copy()
env.update(HOME=str(root), TMPDIR=str(root / 'tmp'), XDG_CACHE_HOME=str(root / 'cache'), TORCH_HOME=str(root / 'cache'), CUDA_CACHE_PATH=str(root / 'cache'), CUDA_VISIBLE_DEVICES='0', PYTHONDONTWRITEBYTECODE='1')
queue = [(arm, seed) for arm in 'ABCDEF' for seed in range(51024101, 51024105)]
running = {}
consumed = 0.0
last = time.monotonic()
failure = None
while queue or running:
    now = time.monotonic()
    consumed += (now - last) * len(running)
    last = now
    for process, (arm, seed, log) in list(running.items()):
        code = process.poll()
        if code is not None:
            log.close()
            del running[process]
            if code != 0:
                failure = f'{arm}_{seed} exited {code}'
    if consumed >= 30 * 3600:
        failure = '30 GPU-hour budget exhausted'
    output = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,used_gpu_memory', '--format=csv,noheader,nounits'], text=True)
    pids = {str(process.pid) for process in running}
    memory = sum(int(line.split(',')[1].strip()) for line in output.splitlines() if line.split(',')[0].strip() in pids)
    with (root / 'logs' / 'main_monitor.jsonl').open('a') as monitor:
        monitor.write(json.dumps({'time': time.time(), 'own_mib': memory, 'gpu_seconds': consumed, 'running': [f'{arm}_{seed}' for arm, seed, _ in running.values()], 'remaining': len(queue)}) + '\n')
    if memory >= 20 * 1024:
        failure = f'own GPU memory exceeded limit: {memory} MiB'
    if failure:
        for process in running:
            process.terminate()
        for process, (_, _, log) in running.items():
            process.wait()
            log.close()
        break
    while queue and len(running) < 3:
        arm, seed = queue.pop(0)
        log = (root / 'logs' / f'{arm}_{seed}.log').open('w')
        process = subprocess.Popen([str(root / 'venv/bin/python'), str(root / 'src/train_single.py'), '--arm', arm, '--seed', str(seed)], cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT)
        running[process] = (arm, seed, log)
    time.sleep(2)
(root / 'results' / 'manager.json').write_text(json.dumps({'failure': failure, 'gpu_seconds': consumed, 'remaining': queue}, indent=2))
if failure:
    raise SystemExit(failure)
