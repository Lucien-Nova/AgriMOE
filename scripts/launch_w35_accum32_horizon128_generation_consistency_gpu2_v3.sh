#!/usr/bin/env bash
set -euo pipefail

cd /home/remote/lichen/code/AgriMoE/AgriMoE
mkdir -p logs/w35_accum32_horizon128_generation_consistency_gpu2_20260914_v3
TOKENIZERS_PARALLELISM=false \
CUDA_VISIBLE_DEVICES=GPU-dbb4587e-0877-e8d9-dd1c-a1745db5d1f0 \
PYTHONPATH=. \
  exec /home/remote/anaconda3/envs/GFM/bin/python -u \
  scripts/run_w35_accum32_horizon128_generation_consistency_gpu2_v3.py \
  --config configs/formal_comparisons/stage3/w35_accum32_horizon128_generation_consistency_gpu2_v3.json \
  --sha256 23b65a62d98ba7d4401ff699dd04cf769c3057884aaee3fca85a1fd35e870143 \
  --mode gpu >> logs/w35_accum32_horizon128_generation_consistency_gpu2_20260914_v3/gpu_v3.log 2>&1
