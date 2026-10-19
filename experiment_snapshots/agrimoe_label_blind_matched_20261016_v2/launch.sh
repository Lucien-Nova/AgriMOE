#!/usr/bin/env bash
set -u
cd /home/remote/lichen/code/AgriMoE/AgriMoE || exit 90
OUT=outputs/agrimoe_label_blind_matched_20261016_v2
PY=/home/remote/anaconda3/envs/GFM/bin/python
if [[ -e "$OUT/exit_code.txt" || -e "$OUT/run_started.lock" ]]; then
  echo 'Refusing a repeated attempt' >&2
  exit 91
fi
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
CUDA_VISIBLE_DEVICES=GPU-cda6fe81-63da-c256-362d-226bd355b6e1 "$PY" "$OUT/run_matched.py" --mode run --config "$OUT/config.json"
rc=$?
printf '%s\n' "$rc" > "$OUT/exit_code.txt"
if [[ "$rc" -eq 0 ]]; then
  CUDA_VISIBLE_DEVICES='' "$PY" "$OUT/audit.py" > "$OUT/audit.log" 2>&1
  audit_rc=$?
  printf '%s\n' "$audit_rc" > "$OUT/audit_exit_code.txt"
  exit "$audit_rc"
fi
exit "$rc"
