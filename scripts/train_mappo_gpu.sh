#!/usr/bin/env bash
set -euo pipefail
repository_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export MAPPO_PYTHON="${MAPPO_PYTHON:-$repository_root/.venv-gpu/bin/python}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
# Keep full float32 arithmetic for comparisons with the CPU checkpoint baseline.
export NVIDIA_TF32_OVERRIDE="${NVIDIA_TF32_OVERRIDE:-0}"
exec bash "$repository_root/scripts/train_mappo_long.sh" --device gpu "$@"
