#!/usr/bin/env bash
set -euo pipefail
cd /home/remote/lichen/code/AgriMoE/AgriMoE
CONFIG=configs/formal_comparisons/stage2/external_llava_seed12_resume_gpu4_v4.json
SHA=bdf6f66e03dd914e4d7ce4ca807e2aa61d05e1e59ba3d04a000d42a79e8e3fc3
RUNNER=scripts/resume_external_llava_seed12_gpu4_v4.py
LOG=logs/external_llava_seed12_resume_gpu4_20260914_v4
mkdir -p "$LOG"
printf '%s BOUND_LAUNCH config_sha256=%s gpu=4\n' "$(date -Is)" "$SHA" >> "$LOG/queue.log"
[[ "$(sha256sum "$CONFIG" | cut -d' ' -f1)" == "$SHA" ]]
CUDA_VISIBLE_DEVICES='' PYTHONPATH=. /home/remote/anaconda3/envs/GFM/bin/python -u "$RUNNER" \
  --config "$CONFIG" --sha256 "$SHA" --mode cpu >> "$LOG/cpu.log" 2>&1
printf '%s CPU_PREFLIGHT_PASS\n' "$(date -Is)" >> "$LOG/queue.log"
CUDA_VISIBLE_DEVICES='' PYTHONPATH=. /home/remote/anaconda3/envs/GFM/bin/python -u "$RUNNER" \
  --config "$CONFIG" --sha256 "$SHA" --mode lane >> "$LOG/lane.log" 2>&1
printf '%s LANE_EXIT_0\n' "$(date -Is)" >> "$LOG/queue.log"
