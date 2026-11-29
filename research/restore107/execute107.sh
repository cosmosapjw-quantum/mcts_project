#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 source107.py
python3 record107.py
python3 sequence107.py
python3 verify107.py
python3 envariance107.py
python3 plot107.py
