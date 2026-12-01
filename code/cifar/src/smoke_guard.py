import os
import subprocess
import sys
import time
from pathlib import Path

root = Path(__file__).resolve().parents[1]
env = os.environ.copy()
env.update(HOME=str(root), TMPDIR=str(root / 'tmp'), XDG_CACHE_HOME=str(root / 'cache'), TORCH_HOME=str(root / 'cache'), CUDA_CACHE_PATH=str(root / 'cache'), CUDA_VISIBLE_DEVICES='0', PYTHONDONTWRITEBYTECODE='1')
with (root / 'logs' / 'smoke.log').open('w') as log:
    process = subprocess.Popen([str(root / 'venv/bin/python'), str(root / 'src/train_single.py'), '--arm', 'C', '--seed', '51024001', '--smoke'], cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT)
    while process.poll() is None:
        output = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,used_gpu_memory', '--format=csv,noheader,nounits'], text=True)
        memory = sum(int(line.split(',')[1].strip()) for line in output.splitlines() if line.split(',')[0].strip() == str(process.pid))
        with (root / 'logs' / 'gpu_memory.log').open('a') as memory_log:
            memory_log.write(f'{time.time()} {memory}\n')
        if memory >= 20 * 1024:
            log.write(f'GPU memory limit reached: {memory} MiB; stopping own process.\n')
            log.flush()
            process.terminate()
            process.wait()
            sys.exit(2)
        time.sleep(2)
    sys.exit(process.returncode)
