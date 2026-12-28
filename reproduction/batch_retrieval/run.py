"""Run the three replicate-retrieval experiments in a separate output directory."""

import os, sys, subprocess
from pathlib import Path
from argparse import ArgumentParser

root = Path(__file__).resolve().parent
parser = ArgumentParser(description=__doc__)
parser.add_argument("--artifacts", required=True)
parser.add_argument("--plates")
parser.add_argument("--output", required=True, type=Path)
a = parser.parse_args()
os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
subprocess.run([sys.executable, root / "encode.py", *sys.argv[1:]], check=True)
for seed in ["31", "37", "41"]:
    subprocess.run([sys.executable, root / "repeat.py", seed], cwd=a.output, check=True)
subprocess.run([sys.executable, root / "stats.py"], cwd=a.output, check=True)
