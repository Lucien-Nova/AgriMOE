#!/usr/bin/env bash
set -eu
HERE="$(cd -- "$(dirname -- "$0")" && pwd)"
mkdir -p "$HERE/runtime_tmp/torchinductor"
export TMPDIR="$HERE/runtime_tmp" TEMP="$HERE/runtime_tmp" TMP="$HERE/runtime_tmp"
export TORCHINDUCTOR_CACHE_DIR="$HERE/runtime_tmp/torchinductor"
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
exec /home/remote/anaconda3/envs/GFM/bin/python "$@"
