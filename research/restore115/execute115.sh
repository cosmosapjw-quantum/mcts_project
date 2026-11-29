#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=12
python3 wave115.py
g++ -std=c++17 -O3 -fopenmp -Wall -Wextra cluster115.cpp -o cluster115
python3 mc115.py
python3 analyze115.py
python3 verify115.py
python3 common_grid115.py
python3 finalize_science115.py
python3 plot115.py
python3 atlas115.py
