#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
# Fresh scratch stage preserving exact relative historical input layout and parent.
python3 plan111.py
python3 extract111.py old
python3 marked111.py
python3 generate111.py
python3 extract111.py external
python3 extract111.py fresh
python3 path111.py
python3 rollout111.py
python3 verify111.py
python3 plot111.py
python3 supplement111.py
