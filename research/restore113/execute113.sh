#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
# In a fresh scratch stage with exact R112 parent and inputs; REGISTRATION.json
# preserves exact selected historical receipts and typed-sort source identities.
python3 policies113.py
python3 replay113.py
python3 wave113.py
python3 local113.py
python3 verify113.py
python3 plot113.py
python3 supplement113.py
