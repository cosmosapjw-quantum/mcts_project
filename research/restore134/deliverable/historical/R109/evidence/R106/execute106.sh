#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 source106.py
python3 phase106.py
python3 verify106.py
python3 weight_check106.py
python3 plot106.py
