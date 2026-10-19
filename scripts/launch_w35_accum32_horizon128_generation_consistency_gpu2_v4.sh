#!/usr/bin/env bash
set -euo pipefail

cd /home/remote/lichen/code/AgriMoE/AgriMoE
mkdir -p logs/w35_accum32_horizon128_generation_consistency_gpu2_20260914_v4
TOKENIZERS_PARALLELISM=false \
CUDA_VISIBLE_DEVICES=GPU-dbb4587e-0877-e8d9-dd1c-a1745db5d1f0 \
PYTHONPATH=. \
  exec /home/remote/anaconda3/envs/GFM/bin/python -u \
  scripts/run_w35_accum32_horizon128_generation_consistency_gpu2_v4.py \
  --config configs/formal_comparisons/stage3/w35_accum32_horizon128_generation_consistency_gpu2_v4.json \
  --sha256 d44b74a32f67b30915c14867a1938b494cffb6cd8a5e755eb7dbc159b418c251 \
  --mode gpu >> logs/w35_accum32_horizon128_generation_consistency_gpu2_20260914_v4/gpu_v4.log 2>&1
