#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/remote/lichen/code/AgriMoE/AgriMoE"
CONFIG="$ROOT/configs/formal_comparisons/stage3/agrimoe_fullscale_training_gpu5_v1.json"
CONFIG_SHA256="c373f39ee739ab3d7c21147a13b7ba4abd20a88878698603f2c31f6791296c1f"
GPU_INDEX=3
GPU_UUID="GPU-7908f748-7881-e0b3-8f8a-2072cefa1d75"
MINIMUM_FREE_MIB=36000
LOG_DIR="$ROOT/logs/agrimoe_fullscale_gpu3_resume_20260916_v1"
GLOBAL_LOCK="$ROOT/logs/agrimoe_fullscale_gpu5_20260915_v1/run.lock"
OUTPUT_DIR="$ROOT/outputs/agrimoe_fullscale_training_20260915_v1"
CACHE_MARKER="$ROOT/outputs/agrimoe_fullscale_cache_20260915_v1/cache_complete.json"
PYTHON="/home/remote/anaconda3/envs/GFM/bin/python"

cd "$ROOT"
mkdir -p "$LOG_DIR"
exec 8>"$GLOBAL_LOCK"
flock -n 8 || {
  echo "another AgriMoE full-scale launcher holds the global run lock" >&2
  exit 73
}

observed_config_sha="$(sha256sum "$CONFIG" | awk '{print $1}')"
[[ "$observed_config_sha" == "$CONFIG_SHA256" ]] || {
  echo "full-scale config SHA-256 mismatch" >&2
  exit 74
}
[[ -s "$CACHE_MARKER" && -s "$OUTPUT_DIR/progress.pt" ]] || {
  echo "complete cache and resumable progress checkpoint are required" >&2
  exit 75
}
[[ ! -e "$OUTPUT_DIR/result.json" ]] || {
  echo "completed result already exists; refusing to resume" >&2
  exit 76
}

IFS=',' read -r observed_uuid free_mib utilization <<<"$(
  nvidia-smi -i "$GPU_INDEX" \
    --query-gpu=uuid,memory.free,utilization.gpu \
    --format=csv,noheader,nounits
)"
observed_uuid="${observed_uuid//[[:space:]]/}"
free_mib="${free_mib//[[:space:]]/}"
utilization="${utilization//[[:space:]]/}"
[[ "$observed_uuid" == "$GPU_UUID" ]] || {
  echo "physical GPU3 UUID mismatch" >&2
  exit 77
}
[[ "$free_mib" -ge "$MINIMUM_FREE_MIB" ]] || {
  echo "GPU3 has insufficient free memory: $free_mib MiB" >&2
  exit 78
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
printf '%s status=resuming source_gpu=5 target_gpu=%s target_uuid=%s free_mib=%s utilization=%s foreign_pids=%q foreign_mib=%s config_sha256=%s\n' \
  "$(date --iso-8601=seconds)" "$GPU_INDEX" "$GPU_UUID" "$free_mib" \
  "$utilization" "$foreign_pids" "$foreign_mib" "$CONFIG_SHA256" \
  | tee -a "$LOG_DIR/launcher.log"

export CUDA_VISIBLE_DEVICES="$GPU_UUID"
export PYTHONPATH="$ROOT"
export TOKENIZERS_PARALLELISM=false
export AGRIMOE_ALLOWED_FOREIGN_GPU_PIDS="$foreign_pids"
export AGRIMOE_ALLOW_DYNAMIC_FOREIGN_GPU_PROCESSES=1
export AGRIMOE_DISABLE_FOREIGN_GPU_MEMORY_CAP=1
export AGRIMOE_EXECUTION_GPU_INDEX="$GPU_INDEX"
export AGRIMOE_EXECUTION_GPU_UUID="$GPU_UUID"

set +e
"$PYTHON" scripts/train_agrimoe_fullscale_v1.py \
  --config "$CONFIG" \
  --config-sha256 "$CONFIG_SHA256" \
  --resume \
  >>"$LOG_DIR/training.log" 2>&1
code=$?
set -e
printf '%s status=training_exit code=%s automatic_test=false\n' \
  "$(date --iso-8601=seconds)" "$code" | tee -a "$LOG_DIR/launcher.log"
exit "$code"
