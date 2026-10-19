#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 3 || $# -gt 4 ]]; then
  echo "usage: $0 MODEL_ID SEED GPU_ID [CLAIM_LOCK]" >&2
  exit 2
fi

ROOT=/home/remote/lichen/code/AgriMoE/AgriMoE
PYTHON=/home/remote/anaconda3/envs/GFM/bin/python
LOCK=configs/formal_comparisons/stage2/track_b_external_formal_training_lock_v1.json
LOCK_SHA=521bc3e224f2150ccc1b47647cb1bcd8adb2880e336387ee2cddcf96be420de3
CLI=scripts/run_track_b_external_formal_train.py

MODEL_ID=$1
SEED=$2
GPU_ID=$3
CLAIM_LOCK=${4:-}

cd "$ROOT"

case "$MODEL_ID" in
  qwen2_5_vl_3b_instruct|llava_v1_5_7b) ;;
  *) echo "unregistered external formal model: $MODEL_ID" >&2; exit 2 ;;
esac
case "$SEED" in
  20260911|20260912|20260913) ;;
  *) echo "unregistered external formal seed: $SEED" >&2; exit 2 ;;
esac
case "$GPU_ID" in
  2|3|4) ;;
  *) echo "GPU must be one of the user-authorized devices: 2, 3, or 4" >&2; exit 2 ;;
esac

if [[ -n "$CLAIM_LOCK" ]]; then
  mkdir -p "$(dirname "$CLAIM_LOCK")"
  exec 9>"$CLAIM_LOCK"
  if ! flock -n 9; then
    echo "formal seed already claimed by another GPU lane: $MODEL_ID seed=$SEED"
    exit 0
  fi
fi

RUN_ROOT=$(jq -er --arg model "$MODEL_ID" --arg seed "$SEED" \
  '.recipes[$model].outputs[$seed]' "$LOCK")
SUMMARY="$RUN_ROOT/formal_training_summary.json"
LOG_PATH="logs/formal_comparisons_v1/track_b_external_formal_${MODEL_ID}_seed${SEED}_v1.log"
mkdir -p "$(dirname "$LOG_PATH")"

COMMON_ARGS=(
  --lock "$LOCK"
  --lock-sha256 "$LOCK_SHA"
  --model-id "$MODEL_ID"
  --seed "$SEED"
  --output-dir "$RUN_ROOT"
)

if [[ -f "$SUMMARY" ]]; then
  "$PYTHON" "$CLI" --mode validate-completed "${COMMON_ARGS[@]}"
  echo "formal seed already complete and identity-checked: $MODEL_ID seed=$SEED"
  exit 0
fi

ACTIVE_PIDS=$(nvidia-smi -i "$GPU_ID" --query-compute-apps=pid \
  --format=csv,noheader,nounits 2>/dev/null | grep -E '^[[:space:]]*[0-9]+' || true)
if [[ -n "$ACTIVE_PIDS" ]]; then
  echo "GPU $GPU_ID is occupied by compute PID(s): $ACTIVE_PIDS" >&2
  exit 75
fi

TRAIN_ARGS=(--mode train "${COMMON_ARGS[@]}")
if [[ -f "$RUN_ROOT/trainer_state.json" ]]; then
  COMPLETED_UPDATES=$(jq -er '.optimizer_updates' "$RUN_ROOT/trainer_state.json")
  if (( COMPLETED_UPDATES > 752 )); then
    echo "trainer state exceeds the frozen 752-update budget" >&2
    exit 1
  fi
  RESUME_ADAPTER=$(jq -er '.last_checkpoint' "$RUN_ROOT/trainer_state.json")
  if [[ ! -d "$RESUME_ADAPTER" ]]; then
    echo "registered resume adapter is missing: $RESUME_ADAPTER" >&2
    exit 1
  fi
  TRAIN_ARGS+=(--adapter "$RESUME_ADAPTER")
fi

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONPATH=.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

CUDA_VISIBLE_DEVICES="$GPU_ID" "$PYTHON" "$CLI" "${TRAIN_ARGS[@]}" \
  2>&1 | tee -a "$LOG_PATH"

"$PYTHON" "$CLI" --mode validate-completed "${COMMON_ARGS[@]}"
echo "external formal training completed: $MODEL_ID seed=$SEED GPU=$GPU_ID"
