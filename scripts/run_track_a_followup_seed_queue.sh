#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 4 ]]; then
  echo "usage: $0 PRIOR_SESSION PHYSICAL_GPU PROTOCOL_SHA MODEL:MODALITY [...]" >&2
  exit 2
fi

PRIOR_SESSION=$1
PHYSICAL_GPU=$2
PROTOCOL_SHA=$3
shift 3
TASKS=("$@")

PYTHON=/home/remote/anaconda3/envs/GFM/bin/python
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
OUTPUT_ROOT="$ROOT/outputs/formal_comparisons_v1/track_a/development/bigearthnet"
LOG_ROOT="$ROOT/logs/formal_comparisons_v1/track_a"
mkdir -p "$LOG_ROOT"

# A follow-up queue may proceed only after its Seed-1 tmux process has fully exited.
while tmux has-session -t "$PRIOR_SESSION" 2>/dev/null; do
  sleep 60
done

validate_complete_run() {
  local model=$1
  local modality=$2
  local seed=$3
  local output="$OUTPUT_ROOT/$modality/$model/seed_$seed"
  [[ -f "$output/summary.json" && -f "$output/history.jsonl" ]]
  [[ $(wc -l < "$output/history.jsonl") -eq 10 ]]
}

# Never hide a failed Seed-1 run by continuing with later seeds.
for task in "${TASKS[@]}"; do
  IFS=: read -r model modality <<< "$task"
  if ! validate_complete_run "$model" "$modality" 20260727; then
    echo "Seed-1 gate failed for $model/$modality; follow-up queue stopped" >&2
    exit 1
  fi
done

for seed in 20260728 20260729; do
  for task in "${TASKS[@]}"; do
    IFS=: read -r model modality <<< "$task"
    output="$OUTPUT_ROOT/$modality/$model/seed_$seed"
    log="$LOG_ROOT/${model,,}_${modality}_seed${seed}.log"
    if validate_complete_run "$model" "$modality" "$seed"; then
      echo "already complete: $model/$modality seed=$seed"
      continue
    fi
    resume_args=()
    if [[ -d "$output" ]]; then
      if [[ ! -f "$output/checkpoint_last.pt" ]]; then
        echo "incomplete output has no resumable checkpoint: $output" >&2
        exit 1
      fi
      resume_args=(--resume "$output/checkpoint_last.pt")
    fi
    echo "starting $model/$modality seed=$seed on physical GPU $PHYSICAL_GPU"
    CUDA_VISIBLE_DEVICES=$PHYSICAL_GPU "$PYTHON" \
      "$ROOT/scripts/train_track_a_common_decoder.py" \
      --model "$model" \
      --dataset bigearthnet \
      --modality "$modality" \
      --seed "$seed" \
      --output-dir "$output" \
      --protocol-sha256 "$PROTOCOL_SHA" \
      --device cuda:0 \
      --workers 4 \
      "${resume_args[@]}" 2>&1 | tee -a "$log"
    validate_complete_run "$model" "$modality" "$seed"
  done
done
