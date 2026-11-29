#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 register117.py
python3 calibrate117.py
python3 phase117.py
python3 clock117.py
python3 verify117.py
python3 plot117.py
python3 atlas117.py
