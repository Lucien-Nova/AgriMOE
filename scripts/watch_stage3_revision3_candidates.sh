#!/usr/bin/env bash

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="/home/remote/anaconda3/envs/GFM/bin/python"
OUTPUT_ROOT="$ROOT/outputs/stage3_revision3_candidates_v1"
LOG="$ROOT/logs/stage3_revision3_aggregate_watch.log"
SEEDS=(20260841 20260842 20260843)

cd "$ROOT"
echo "$(date --iso-8601=seconds) waiting for Stage 3 Revision 3 folds" | tee "$LOG"
while true; do
  active=0
  for seed in "${SEEDS[@]}"; do
    if tmux has-session -t "agrimoe-s3r3-$seed" 2>/dev/null; then
      active=1
    fi
  done
  if [[ "$active" -eq 0 ]]; then
    break
  fi
  sleep 60
done

# Aggregation is fail-closed: all three engineering summaries must exist first.
for seed in "${SEEDS[@]}"; do
  summary="$OUTPUT_ROOT/seed_$seed/candidate_fold_summary.json"
  if [[ ! -f "$summary" ]]; then
    echo "$(date --iso-8601=seconds) missing fold summary: $summary" | tee -a "$LOG"
    exit 1
  fi
done

echo "$(date --iso-8601=seconds) all folds complete; starting frozen aggregation" | tee -a "$LOG"
set +e
"$PYTHON" scripts/aggregate_stage3_revision3_candidates.py \
  --run-roots \
    "$OUTPUT_ROOT/seed_20260841" \
    "$OUTPUT_ROOT/seed_20260842" \
    "$OUTPUT_ROOT/seed_20260843" \
  --expected-teacher-epochs 3 \
  --expected-continuation-epochs 1 \
  --expected-calibration-count 4800 \
  --expected-generation-count 1200 \
  --output "$OUTPUT_ROOT/candidate_aggregate.json" \
  2>&1 | tee -a "$LOG"
status="${PIPESTATUS[0]}"
set -e
echo "$(date --iso-8601=seconds) aggregation_exit_code=$status" | tee -a "$LOG"
exit "$status"
