#!/usr/bin/env bash
set -euo pipefail
cd /home/remote/lichen/code/AgriMoE/AgriMoE
GPU=${1:?GPU required}
SEED=${2:?Seed required}
case "$GPU:$SEED" in
  2:20260911|3:20260912|4:20260913) ;;
  *) echo 'Unregistered GPU/seed lane' >&2; exit 2 ;;
esac
mkdir -p logs/external_track_b_formal_test_v1
exec >>"logs/external_track_b_formal_test_v1/lane_gpu${GPU}.log" 2>&1
export CUDA_VISIBLE_DEVICES="$GPU"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=.
export PYTHONUNBUFFERED=1
for MODEL in qwen llava; do
  while true; do
    APPS=$(nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader,nounits)
    if ! printf '%s\n' "$APPS" | grep -qE '^[[:space:]]*[0-9]+'; then break; fi
    echo "$(date -Is) waiting for GPU $GPU"
    sleep 60
  done
  echo "$(date -Is) starting ${MODEL}_${SEED}"
  /home/remote/anaconda3/envs/GFM/bin/python scripts/run_external_track_b_test.py \
    --lock configs/formal_comparisons/stage2/track_abc_final_execution_lock_r2.json \
    --sha256 a22c3d065299f8ccdfe31426c7503934afc22e8e7ae97e80d3cb591da31d33d8 \
    --job "${MODEL}_${SEED}"
  echo "$(date -Is) completed ${MODEL}_${SEED}"
  sleep 60
done
