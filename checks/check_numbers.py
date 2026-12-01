#!/usr/bin/env python3
"""Recompute each non-parameter inventory row from the supplied inputs."""
import json
import math
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
reference = json.loads((ROOT / 'checks/reference.json').read_text())
outputs = {}
for source, script in (('T', 'theory/numbers_all.py'), ('L', 'code/recompute_L.py')):
    process = subprocess.run([sys.executable, script], cwd=ROOT, text=True, capture_output=True, check=True)
    values = {}
    for line in process.stdout.splitlines():
        fields = line.split(maxsplit=1)
        if len(fields) == 2 and fields[0].isdigit():
            values[int(fields[0])] = fields[1]
    outputs[source] = values

counts = {'PASS': 0, 'FAIL': 0}
print('id | paper | computed | PASS/FAIL')
for key, spec in sorted(reference.items(), key=lambda item: int(item[0])):
    i = int(key)
    actual = outputs[spec['source']][i]
    expected = spec['reference']
    if isinstance(expected, (int, float)):
        number = float(actual)
        passed = math.isclose(number, expected, rel_tol=2e-5, abs_tol=0.001 if i == 256 else 1e-5)
        # These are strict statements in the paper, not rounding comparisons.
        if i == 77:
            passed = number == 4
        elif i == 220:
            passed = number <= 2.09
        elif i == 304:
            passed = number <= 0.227
    else:
        passed = actual == expected
    status = 'PASS' if passed else 'FAIL'
    counts[status] += 1
    print(f"{i} | {spec['paper']} | {actual} | {status}")
print(f"Totals: {counts['PASS']} PASS, {counts['FAIL']} FAIL; {sum(counts.values())} checked")
sys.exit(bool(counts['FAIL']))
