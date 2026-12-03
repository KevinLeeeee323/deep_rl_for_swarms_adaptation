#!/usr/bin/env bash
# Linux equivalent of train_mappo_long.ps1. Extra Python CLI options override defaults.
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
arguments=()
dry_run=false
for argument in "$@"; do
    if [[ "$argument" == --dry-run ]]; then
        dry_run=true
    else
        arguments+=("$argument")
    fi
done
command=("$python_executable" -u -m deep_rl_for_swarms.run_multiagent_mappo
    --num-timesteps 10240000 --seed 1
    --rollout-steps 2048 --minibatch-steps 64 --epochs 5
    --learning-rate-schedule cosine --learning-rate 0.0003 --min-learning-rate 0.00001
    --entropy-coef 0.001 --entropy-coef-schedule constant --min-entropy-coef 0
    --capture-bonus 1 --replay-mode none
    --eval-interval 100000 --eval-episodes 20 --eval-seed 10000
    --checkpoint-interval 50000 --test-interval 200000
    --test-episodes 200 --test-seed 30000 --test-workers 8 --log-dir runs
    "${arguments[@]}")
printf 'Command: '
printf '%q ' "${command[@]}"
printf '\n'
if "$dry_run"; then exit 0; fi
mkdir -p logs
log_path="logs/mappo_long_$(date +%Y%m%d_%H%M%S_%N).log"
printf 'Console log: %s\n' "$log_path"
"${command[@]}" 2>&1 | tee "$log_path"
