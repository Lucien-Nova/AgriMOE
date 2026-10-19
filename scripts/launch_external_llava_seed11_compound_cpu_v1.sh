#!/usr/bin/env bash
set -euo pipefail

cd /home/remote/lichen/code/AgriMoE/AgriMoE
mkdir -p logs/external_llava_seed11_compound_finalize_20260914_v1
CUDA_VISIBLE_DEVICES="" PYTHONPATH=. \
  exec /home/remote/anaconda3/envs/GFM/bin/python -u \
  scripts/finalize_external_llava_seed11_compound_cpu_v1.py \
  --config configs/formal_comparisons/stage2/external_llava_seed11_compound_finalize_cpu_v1.json \
  --sha256 14d515f31c052bd5a6f7902a77e8c5c82f6e94732f76109b01e0b8a68e30b02d \
  > logs/external_llava_seed11_compound_finalize_20260914_v1/cpu.log 2>&1
