#!/usr/bin/env bash
set -euo pipefail
repository_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
python_executable="${MAPPO_PYTHON:-$repository_root/.venv/bin/python}"
cd -- "$repository_root"
export MPLBACKEND="${MPLBACKEND:-Agg}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:--1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export PYTHONIOENCODING=utf-8
exec "$python_executable" -u scripts/run_mappo_experiments.py "$@"
