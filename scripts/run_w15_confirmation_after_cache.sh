#!/usr/bin/env bash
set -euo pipefail
cd /home/remote/lichen/code/AgriMoE/AgriMoE
CACHE=outputs/uft_r2s_confidence_gated_w15_confirmation_v1/confirmation_feature_cache.pt
while [[ ! -f "$CACHE" ]]; do sleep 10; done
CUDA_VISIBLE_DEVICES=5 PYTHONPATH=. /home/remote/anaconda3/envs/GFM/bin/python \
  scripts/confirm_uft_r2s_confidence_gated_w15.py 2>&1 | \
  tee outputs/uft_r2s_confidence_gated_w15_confirmation_v1/confirmation_gpu5.log
