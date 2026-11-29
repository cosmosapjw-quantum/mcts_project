#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
# Use a new scratch stage preserving the original relative input layout; do not overwrite a published release.
python3 bridge109.py
python3 plot109.py
python3 integrate109.py
python3 render109.py
python3 package109.py
