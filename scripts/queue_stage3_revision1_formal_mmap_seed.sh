#!/usr/bin/env bash

set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "usage: $0 <seed> <candidate-gpu> [candidate-gpu ...]" >&2
  exit 2
fi

SEED="$1"
shift
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
QUEUE_LOG="$ROOT/logs/stage3_revision1_formal_mmap_seed_${SEED}_queue.log"

mkdir -p "$ROOT/logs"
if [[ -e "$QUEUE_LOG" ]]; then
  echo "refusing to overwrite Stage 3 mmap queue log for Seed $SEED" >&2
  exit 1
fi

echo "$(date --iso-8601=seconds) seed=$SEED candidates=$*" | tee "$QUEUE_LOG"
while true; do
  for gpu_index in "$@"; do
    inventory=$(nvidia-smi --id="$gpu_index" \
      --query-gpu=name,memory.used,memory.total \
      --format=csv,noheader,nounits 2>/dev/null || true)
    IFS=',' read -r gpu_name memory_used memory_total <<<"$inventory"
    gpu_name="${gpu_name#${gpu_name%%[![:space:]]*}}"
    memory_used="${memory_used//[[:space:]]/}"
    memory_total="${memory_total//[[:space:]]/}"
    [[ "$gpu_name" == "NVIDIA A40" ]] || continue
    [[ "$memory_used" =~ ^[0-9]+$ && "$memory_total" =~ ^[0-9]+$ ]] || continue

    # The low-memory threshold also excludes launchers that have allocated a model.
    if (( memory_total >= 46000 && memory_used <= 512 )); then
      echo "$(date --iso-8601=seconds) selected_gpu=$gpu_index" | tee -a "$QUEUE_LOG"
      exec "$ROOT/scripts/run_stage3_revision1_formal_mmap_seed.sh" \
        "$SEED" "$gpu_index"
    fi
  done
  echo "$(date --iso-8601=seconds) waiting_for_free_a40" >>"$QUEUE_LOG"
  sleep 60
done
