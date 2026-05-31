"""
run_all.py
----------
Runs the entire project in sequence — Days 1 through 4.
Use this to regenerate all results from scratch.

Run with:
    python run_all.py
"""

import subprocess
import sys
import os
import time

scripts = [
    ("Day 1 — Validation",      "main.py"),
    ("Day 2 — Static plots",    "run_day2.py"),
    ("Day 3 — Animations",      "run_day3.py"),
    ("Day 4 — Morse + KP + Custom", "run_day4.py"),
]

print("=" * 58)
print("  QM Solver — Full Run")
print("=" * 58)

total_start = time.time()

for label, script in scripts:
    print(f"\n▶  {label}  ({script})")
    print("─" * 58)
    start = time.time()
    result = subprocess.run([sys.executable, script], capture_output=False)
    elapsed = time.time() - start
    if result.returncode == 0:
        print(f"  ✓ Done in {elapsed:.1f}s")
    else:
        print(f"  ✗ Failed (exit code {result.returncode})")
        sys.exit(1)

total = time.time() - total_start
print(f"\n{'='*58}")
print(f"  All done in {total:.1f}s")
print(f"  Results saved to  results/")
files = sorted(os.listdir('results'))
print(f"  {len(files)} files generated")
print(f"{'='*58}")