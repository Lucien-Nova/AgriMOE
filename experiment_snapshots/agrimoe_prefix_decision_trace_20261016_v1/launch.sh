#!/usr/bin/env bash
set -u
cd /home/remote/lichen/code/AgriMoE/AgriMoE || exit 90
OUT=outputs/agrimoe_prefix_decision_trace_20261016_v1
PY=/home/remote/anaconda3/envs/GFM/bin/python
if [[ -e "$OUT/run_started.lock" || -e "$OUT/exit_code.txt" ]]; then exit 91; fi
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
CUDA_VISIBLE_DEVICES=GPU-cda6fe81-63da-c256-362d-226bd355b6e1 "$PY" "$OUT/run_trace.py" --mode run --config "$OUT/config.json"
rc=$?
printf '%s\n' "$rc" > "$OUT/exit_code.txt"
if [[ "$rc" -eq 0 ]]; then
 CUDA_VISIBLE_DEVICES='' "$PY" "$OUT/run_trace.py" --mode audit --config "$OUT/config.json" > "$OUT/audit.log" 2>&1
 rc=$?
 printf '%s\n' "$rc" > "$OUT/audit_exit_code.txt"
fi
exit "$rc"
