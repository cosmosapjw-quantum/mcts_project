#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
# Fresh scratch stage, with the registered source manifests, original archives and exact plans.
# Existing registered plans and REGISTRATION.json must be copied byte-exact to scratch.
O="$PWD/../mqft_restore49_20261126"; P="$PWD/../mqft_restore39_20261125/repo"
for L in 13 15 17 19 21; do PYTHONPATH="$O/family/L$L/python" "$P/.venv/bin/python" generate116.py "$L"; done
for L in 13 15 17 19 21; do PYTHONPATH="$O/family/L$L/python" "$P/.venv/bin/python" extract116.py "$L"; done
python3 analyze116.py
python3 finite116.py
python3 plot116.py
python3 atlas116.py
