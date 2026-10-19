#!/usr/bin/env bash
set -euo pipefail

# Preserve the four-card allocation by launching immediately after RSGPT exits.
ROOT=/home/remote/lichen/code/AgriMoE
CODE="$ROOT/AgriMoE"
RSGPT_MARKER="$CODE/outputs/formal_comparisons_v1/reproduction_formal/rsgpt_audit/FORMAL_TRAINING_COMPLETE"
RSGPT_SESSION=rsgpt_reproduction_formal_4xa40
POLL_SECONDS=${POLL_SECONDS:-30}

while [[ ! -f "$RSGPT_MARKER" ]]; do
  if ! tmux has-session -t "$RSGPT_SESSION" 2>/dev/null; then
    echo "RSGPT session exited without completion marker; refusing to continue" >&2
    exit 2
  fi
  echo "[$(date --iso-8601=seconds)] waiting for RSGPT formal completion"
  sleep "$POLL_SECONDS"
done

for gpu_id in 1 2 3 4; do
  while true; do
    used_mib=$(nvidia-smi --id="$gpu_id" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
    (( used_mib <= 1024 )) && break
    sleep 10
  done
done

cd "$CODE"
exec env GPU_IDS=1,2,3,4 MASTER_PORT=29651 \
  bash scripts/run_agrillava_reproduction_formal_4xa40.sh
