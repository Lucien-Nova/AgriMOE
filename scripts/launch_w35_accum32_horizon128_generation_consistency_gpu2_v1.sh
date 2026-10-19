#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT=/home/remote/lichen/code/AgriMoE/AgriMoE
CONFIG=configs/formal_comparisons/stage3/w35_accum32_horizon128_generation_consistency_gpu2_v1.json
CONFIG_SHA=b1e4d59b1ed77f75f619ae172e86e257a08379721bead3f10fec90a98d01bc0d
GPU_UUID=GPU-dbb4587e-0877-e8d9-dd1c-a1745db5d1f0
LOG_DIR=logs/w35_accum32_horizon128_generation_consistency_gpu2_20260914_v1

cd "$PROJECT_ROOT"
mkdir -p "$LOG_DIR"
CUDA_VISIBLE_DEVICES="$GPU_UUID" PYTHONPATH=. \
  exec /home/remote/anaconda3/envs/GFM/bin/python -u \
  scripts/run_w35_accum32_horizon128_generation_consistency_gpu2_v1.py \
  --config "$CONFIG" --sha256 "$CONFIG_SHA" --mode gpu \
  >> "$LOG_DIR/gpu_v1.log" 2>&1
