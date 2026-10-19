#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT=/home/remote/lichen/code/AgriMoE/AgriMoE
CONFIG_PATH=configs/formal_comparisons/stage3/w35_accum32_horizon128_generation_consistency_gpu5_v1.json
CONFIG_SHA=eacbde9c1ac891c5715f86574cbba7b9543a8701754c86af93605bb45af3e363
GPU_UUID=GPU-6277c062-34f6-99c8-c94b-728ea2a63b82
LOG_DIR=logs/w35_accum32_horizon128_generation_consistency_gpu5_20260913_v1
OUTPUT_DIR=outputs/w35_accum32_horizon128_generation_consistency_gpu5_20260913_v1

cd "$PROJECT_ROOT"
mkdir -p "$LOG_DIR"
exec 9>"$LOG_DIR/queue.lock"
flock -n 9 || { echo "duplicate queue refused" >&2; exit 73; }
[[ ! -e "$OUTPUT_DIR" ]] || { echo "training output already exists" >&2; exit 74; }

while true; do
  actual_uuid=$(nvidia-smi -i 5 --query-gpu=uuid --format=csv,noheader,nounits | tr -d ' ')
  free_mib=$(nvidia-smi -i 5 --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')
  foreign_pids=$(nvidia-smi -i 5 --query-compute-apps=pid --format=csv,noheader,nounits \
    | grep -E '^[0-9]+$' || true)
  [[ "$actual_uuid" == "$GPU_UUID" ]] || { echo "wrong physical GPU5" >&2; exit 75; }
  if [[ "$free_mib" -ge 24000 && -z "$foreign_pids" ]]; then
    break
  fi
  printf '%s WAIT free_mib=%s foreign_pids=%s\n' \
    "$(date --iso-8601=seconds)" "$free_mib" "${foreign_pids//$'\n'/,}" \
    >> "$LOG_DIR/queue_v1.log"
  sleep 300
done

printf '%s LAUNCH config_sha256=%s gpu_uuid=%s free_mib=%s\n' \
  "$(date --iso-8601=seconds)" "$CONFIG_SHA" "$GPU_UUID" "$free_mib" \
  >> "$LOG_DIR/queue_v1.log"
set +e
CUDA_VISIBLE_DEVICES="$GPU_UUID" PYTHONPATH=. \
  /home/remote/anaconda3/envs/GFM/bin/python \
  scripts/run_w35_accum32_horizon128_generation_consistency_gpu5_v1.py \
  --config "$CONFIG_PATH" --sha256 "$CONFIG_SHA" --mode gpu \
  >> "$LOG_DIR/gpu_v1.log" 2>&1
exit_code=$?
set -e
printf '%s EXIT code=%s no_retry=true\n' "$(date --iso-8601=seconds)" "$exit_code" \
  >> "$LOG_DIR/queue_v1.log"
exit "$exit_code"
