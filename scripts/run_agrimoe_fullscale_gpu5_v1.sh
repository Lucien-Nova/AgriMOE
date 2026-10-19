#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/remote/lichen/code/AgriMoE/AgriMoE"
CONFIG="$ROOT/configs/formal_comparisons/stage3/agrimoe_fullscale_training_gpu5_v1.json"
CONFIG_SHA256="c373f39ee739ab3d7c21147a13b7ba4abd20a88878698603f2c31f6791296c1f"
GPU_INDEX=5
GPU_UUID="GPU-6277c062-34f6-99c8-c94b-728ea2a63b82"
MINIMUM_FREE_MIB=36000
MAXIMUM_FOREIGN_MIB=8192
LOG_DIR="$ROOT/logs/agrimoe_fullscale_gpu5_20260915_v1"
OUTPUT_DIR="$ROOT/outputs/agrimoe_fullscale_training_20260915_v1"
PYTHON="/home/remote/anaconda3/envs/GFM/bin/python"

cd "$ROOT"
mkdir -p "$LOG_DIR"
exec 8>"$LOG_DIR/run.lock"
flock -n 8 || {
  echo "another AgriMoE full-scale launcher holds the run lock" >&2
  exit 73
}

observed_config_sha="$(sha256sum "$CONFIG" | awk '{print $1}')"
[[ "$observed_config_sha" == "$CONFIG_SHA256" ]] || {
  echo "full-scale config SHA-256 mismatch" >&2
  exit 74
}

IFS=',' read -r observed_uuid free_mib <<<"$(
  nvidia-smi -i "$GPU_INDEX" \
    --query-gpu=uuid,memory.free \
    --format=csv,noheader,nounits
)"
observed_uuid="${observed_uuid//[[:space:]]/}"
free_mib="${free_mib//[[:space:]]/}"
[[ "$observed_uuid" == "$GPU_UUID" ]] || {
  echo "physical GPU5 UUID mismatch" >&2
  exit 75
}
[[ "$free_mib" -ge "$MINIMUM_FREE_MIB" ]] || {
  echo "GPU5 has insufficient free memory: $free_mib MiB" >&2
  exit 76
}

foreign_pids=""
foreign_mib=0
while IFS=',' read -r process_uuid process_pid process_mib; do
  process_uuid="${process_uuid//[[:space:]]/}"
  process_pid="${process_pid//[[:space:]]/}"
  process_mib="${process_mib//[[:space:]]/}"
  [[ "$process_uuid" == "$GPU_UUID" && "$process_pid" =~ ^[0-9]+$ ]] || continue
  foreign_pids="${foreign_pids:+$foreign_pids,}$process_pid"
  foreign_mib=$((foreign_mib + process_mib))
done < <(
  nvidia-smi \
    --query-compute-apps=gpu_uuid,pid,used_memory \
    --format=csv,noheader,nounits
)
[[ "$foreign_mib" -le "$MAXIMUM_FOREIGN_MIB" ]] || {
  echo "pre-existing GPU5 workload exceeds safe shared cap: $foreign_mib MiB" >&2
  exit 77
}

printf '%s status=launching config_sha256=%s gpu_uuid=%s free_mib=%s foreign_pids=%q foreign_mib=%s\n' \
  "$(date --iso-8601=seconds)" "$CONFIG_SHA256" "$GPU_UUID" "$free_mib" \
  "$foreign_pids" "$foreign_mib" | tee -a "$LOG_DIR/launcher.log"

export CUDA_VISIBLE_DEVICES="$GPU_UUID"
export PYTHONPATH="$ROOT"
export AGRIMOE_ALLOWED_FOREIGN_GPU_PIDS="$foreign_pids"

"$PYTHON" scripts/build_agrimoe_fullscale_cache_v1.py \
  --config "$CONFIG" \
  --config-sha256 "$CONFIG_SHA256" \
  >>"$LOG_DIR/cache.log" 2>&1

if [[ -f "$OUTPUT_DIR/result.json" ]]; then
  echo "completed result already exists; refusing to retrain" >&2
  exit 78
fi

resume_args=()
if [[ -f "$OUTPUT_DIR/progress.pt" ]]; then
  resume_args+=(--resume)
elif [[ -e "$OUTPUT_DIR" ]]; then
  echo "training output exists without a resumable progress checkpoint" >&2
  exit 79
fi

set +e
"$PYTHON" scripts/train_agrimoe_fullscale_v1.py \
  --config "$CONFIG" \
  --config-sha256 "$CONFIG_SHA256" \
  "${resume_args[@]}" \
  >>"$LOG_DIR/training.log" 2>&1
code=$?
set -e
printf '%s status=training_exit code=%s automatic_test=false\n' \
  "$(date --iso-8601=seconds)" "$code" | tee -a "$LOG_DIR/launcher.log"
exit "$code"
