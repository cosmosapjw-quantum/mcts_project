#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
# Fresh scratch stage, exact historical sources and binaries required.
python3 plan112.py
python3 topology112.py old
python3 support112.py
python3 generate112.py
python3 topology112.py r110
python3 topology112.py r111
python3 topology112.py fresh
python3 evaluate112.py
python3 verify112.py
python3 plot112.py
python3 supplement112.py
