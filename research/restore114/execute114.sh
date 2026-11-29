#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
# Fresh scratch stage with same R113 parent and exact input layout.
python3 register114.py
python3 acquire114.py
python3 spatial114.py
python3 blockers114.py
python3 summarize114.py
python3 plot114.py
python3 atlas114.py
