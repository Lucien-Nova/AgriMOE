#!/usr/bin/env bash
set -euo pipefail

# Wait for an actually idle GPU 3, then run the two missing-checkpoint baseline smokes serially.
ROOT=/home/remote/lichen/code/AgriMoE
CODE="$ROOT/AgriMoE"
GPU_ID=3
POLL_SECONDS=${POLL_SECONDS:-300}
RSGPT_MARKER="$CODE/outputs/formal_comparisons_v1/reproduction_smoke/rsgpt/SMOKE_COMPLETE"
AGRILLAVA_MARKER="$CODE/outputs/formal_comparisons_v1/reproduction_smoke/agrillava/stage2/mm_projector.bin"
AGRILLAVA_ENV_READY="$CODE/outputs/formal_comparisons_v1/reproduction_data_audit/AGRILLAVA_ENV_READY"

wait_for_gpu() {
  local minimum_free_mib=$1
  while true; do
    local free
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$GPU_ID" | tr -d ' ')
    if [[ "$free" =~ ^[0-9]+$ ]] && (( free >= minimum_free_mib )); then
      echo "[ready] GPU $GPU_ID memory.free=${free}MiB requirement=${minimum_free_mib}MiB"
      return
    fi
    echo "[wait] GPU $GPU_ID memory.free=${free:-unknown}MiB requirement=${minimum_free_mib}MiB; sleeping ${POLL_SECONDS}s"
    sleep "$POLL_SECONDS"
  done
}

wait_for_file() {
  local path=$1
  while [[ ! -e "$path" ]]; do
    echo "[wait] prerequisite is not ready: $path"
    sleep "$POLL_SECONDS"
  done
}

cd "$CODE"
if [[ ! -e "$RSGPT_MARKER" ]]; then
  # The observed one-step RSGPT peak is about 30.1 GiB; retain a safety margin.
  wait_for_gpu 32768
  bash scripts/run_rsgpt_reproduction_smoke.sh "$GPU_ID"
else
  echo "[skip] RSGPT smoke already complete"
fi

if [[ ! -e "$AGRILLAVA_MARKER" ]]; then
  wait_for_file "$AGRILLAVA_ENV_READY"
  # Vicuna-7B plus CLIP is smaller than the completed Vicuna-13B RSGPT smoke.
  wait_for_gpu 30720
  bash scripts/run_agrillava_reproduction_smoke.sh "$GPU_ID"
else
  echo "[skip] Agri-LLaVA smoke already complete"
fi

echo "[done] reproduction smoke queue complete"
