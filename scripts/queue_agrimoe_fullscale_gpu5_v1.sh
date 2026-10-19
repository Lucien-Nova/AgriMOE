#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/remote/lichen/code/AgriMoE/AgriMoE"
GPU_UUID="GPU-6277c062-34f6-99c8-c94b-728ea2a63b82"
LOG_DIR="$ROOT/logs/agrimoe_fullscale_gpu5_20260915_v1"
READY_MARKER="$ROOT/outputs/agrimoe_fullscale_data_20260915_v1/cpu_preflight_pass.json"
LAUNCHER="$ROOT/scripts/run_agrimoe_fullscale_gpu5_v1.sh"
REQUIRED_FREE_MIB=36000
MAX_FOREIGN_MIB=8192
MAX_UTILIZATION=100
REQUIRED_IDLE_CHECKS=1
POLL_SECONDS=30

mkdir -p "$LOG_DIR"
exec 9>"$LOG_DIR/queue.lock"
if ! flock -n 9; then
  echo "another AgriMoE full-scale GPU5 queue already holds the lock" >&2
  exit 2
fi

echo "$$" >"$LOG_DIR/queue.pid"
cleanup() {
  rm -f "$LOG_DIR/queue.pid"
}
trap cleanup EXIT

idle_checks=0
while true; do
  timestamp="$(date --iso-8601=seconds)"
  if [[ ! -s "$READY_MARKER" || ! -x "$LAUNCHER" ]]; then
    idle_checks=0
    printf '%s status=waiting_for_cpu_preflight ready_marker=%q launcher=%q\n' \
      "$timestamp" "$READY_MARKER" "$LAUNCHER"
    sleep "$POLL_SECONDS"
    continue
  fi

  gpu_row="$(nvidia-smi -i "$GPU_UUID" \
    --query-gpu=uuid,memory.free,utilization.gpu \
    --format=csv,noheader,nounits | head -n 1)"
  IFS=',' read -r observed_uuid free_mib utilization <<<"$gpu_row"
  observed_uuid="${observed_uuid//[[:space:]]/}"
  free_mib="${free_mib//[[:space:]]/}"
  utilization="${utilization//[[:space:]]/}"
  if [[ "$observed_uuid" != "$GPU_UUID" ]]; then
    echo "$timestamp status=gpu_uuid_mismatch observed=$observed_uuid expected=$GPU_UUID" >&2
    exit 3
  fi

  compute_rows="$(nvidia-smi \
    --query-compute-apps=gpu_uuid,pid,used_memory \
    --format=csv,noheader,nounits \
    | awk -F',' -v uuid="$GPU_UUID" '{gsub(/[[:space:]]/, "", $1); if ($1 == uuid) print $2 "," $3}')"
  compute_pids="$(printf '%s\n' "$compute_rows" | awk -F',' 'NF >= 2 {gsub(/[[:space:]]/, "", $1); print $1}')"
  foreign_mib="$(printf '%s\n' "$compute_rows" | awk -F',' 'NF >= 2 {gsub(/[[:space:]]/, "", $2); sum += $2} END {print sum + 0}')"
  if [[ "$free_mib" -ge "$REQUIRED_FREE_MIB" && "$foreign_mib" -le "$MAX_FOREIGN_MIB" && "$utilization" -le "$MAX_UTILIZATION" ]]; then
    idle_checks=$((idle_checks + 1))
  else
    idle_checks=0
  fi
  printf '%s status=waiting_for_safe_shared_gpu free_mib=%s utilization=%s compute_pids=%q foreign_mib=%s idle_checks=%d/%d\n' \
    "$timestamp" "$free_mib" "$utilization" "$compute_pids" "$foreign_mib" "$idle_checks" "$REQUIRED_IDLE_CHECKS"

  if [[ "$idle_checks" -ge "$REQUIRED_IDLE_CHECKS" ]]; then
    break
  fi
  sleep "$POLL_SECONDS"
done

echo "$(date --iso-8601=seconds) status=launching gpu_uuid=$GPU_UUID"
cd "$ROOT"
exec env CUDA_VISIBLE_DEVICES="$GPU_UUID" bash "$LAUNCHER"
