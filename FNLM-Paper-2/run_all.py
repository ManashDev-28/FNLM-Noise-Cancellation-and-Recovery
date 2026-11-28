"""Run each numbered FNLM experiment in order using the current Python interpreter."""
from pathlib import Path
import os
import subprocess
import sys

root = Path(__file__).resolve().parent
environment = dict(os.environ, OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
for experiment in sorted((root/'experiments').glob('[0-9][0-9]_*.py')):
    print(f'Running {experiment.name}', flush=True)
    subprocess.run([sys.executable, str(experiment)], cwd=root,
                   env=environment, check=True)
subprocess.run([sys.executable, str(root/'figures.py')], cwd=root,
               env=environment, check=True)
