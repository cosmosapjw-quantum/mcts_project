#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 source104.py
python3 native104.py
python3 thermo104.py
python3 verify104.py
python3 plot104.py
