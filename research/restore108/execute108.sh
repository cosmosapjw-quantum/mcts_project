#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 source108.py
python3 audit108.py
../mqft_native_wave_state14_20261123/venv/bin/python eval108.py
python3 verify108.py
python3 plot108.py
