#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
# Historical raw and original archives required. Use fresh scratch stage with same input layout.
python3 plan110.py
python3 extract110.py
python3 fit110.py
python3 generate110.py
python3 fresh110.py
python3 evaluate110.py
python3 verify110.py
python3 plot110.py

python3 supplement110.py
