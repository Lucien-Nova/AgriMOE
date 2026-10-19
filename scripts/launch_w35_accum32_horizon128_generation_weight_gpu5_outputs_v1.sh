#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/remote/lichen/code/AgriMoE/AgriMoE
CONFIG=configs/formal_comparisons/stage3/w35_accum32_horizon128_generation_weight_monitor_outputs_gpu5_v1.json
CONFIG_SHA=9a598e3abeb3a20e09e64127ec2124b168d577417b09f12d27dc21a20279e993
CPU_AUDIT_SHA=88b0b69709dae810de6141a34932e29ed7dd532c3411b39b45e0fac362b0d1e7
GPU_UUID=GPU-6277c062-34f6-99c8-c94b-728ea2a63b82
LOGDIR=logs/w35_accum32_horizon128_generation_weight_monitor_outputs_gpu5_20260911_v1

cd "$ROOT"
mkdir -p "$LOGDIR"
exec 9>"$LOGDIR/launch.lock"
flock -n 9 || { echo "duplicate launch refused" >&2; exit 73; }

actual_uuid=$(nvidia-smi -i 5 --query-gpu=uuid --format=csv,noheader,nounits | tr -d ' ')
free_mib=$(nvidia-smi -i 5 --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')
foreign_pids=$(nvidia-smi -i 5 --query-compute-apps=pid --format=csv,noheader,nounits \
  | grep -E '^[0-9]+$' || true)
[[ "$actual_uuid" == "$GPU_UUID" ]] || { echo "wrong physical GPU5" >&2; exit 75; }
[[ "$free_mib" -ge 24000 && -z "$foreign_pids" ]] || {
  echo "GPU5 is not exclusively available: free_mib=$free_mib foreign_pids=${foreign_pids//$'\n'/,}" >&2
  exit 76
}

printf '%s LAUNCH config_sha256=%s cpu_audit_sha256=%s gpu_uuid=%s free_mib=%s\n' \
  "$(date --iso-8601=seconds)" "$CONFIG_SHA" "$CPU_AUDIT_SHA" "$GPU_UUID" "$free_mib" \
  >> "$LOGDIR/launch_v1.log"
set +e
CUDA_VISIBLE_DEVICES="$GPU_UUID" PYTHONPATH=. \
  /home/remote/anaconda3/envs/GFM/bin/python \
  scripts/evaluate_w35_accum32_horizon128_generation_weight_gpu5_outputs_v1.py \
  --config "$CONFIG" --sha256 "$CONFIG_SHA" --mode gpu \
  --cpu-audit-sha256 "$CPU_AUDIT_SHA" \
  >> "$LOGDIR/gpu_v1.log" 2>&1
code=$?
set -e
printf '%s EXIT code=%s no_retry=true\n' "$(date --iso-8601=seconds)" "$code" \
  >> "$LOGDIR/launch_v1.log"
exit "$code"
