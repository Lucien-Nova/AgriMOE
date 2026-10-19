#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 3 ]]; then
  echo "usage: $0 CONFIG CONFIG_SHA256 GPU_ID" >&2
  exit 2
fi

cd /home/remote/lichen/code/AgriMoE/AgriMoE

CONFIG=$1
CONFIG_SHA=$2
GPU_ID=$3
PYTHON=/home/remote/anaconda3/envs/GFM/bin/python
CLI=scripts/run_external_vlm_unified.py

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONPATH=.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

RECIPE_ID=$(jq -r '.recipe_id' "$CONFIG")
RUN_ROOT=$(jq -r '.outputs.training' "$CONFIG")
CALIBRATION_ROOT=$(jq -r '.outputs.calibration' "$CONFIG")
SMOKE_ROOT=$(jq -r '.outputs.smoke' "$CONFIG")
LOG_PATH=$(jq -r '.outputs.log' "$CONFIG")
TOTAL_UPDATES=$(jq -r '.training.total_updates' "$CONFIG")

mkdir -p "$(dirname "$LOG_PATH")" "$CALIBRATION_ROOT"

run_gpu() {
  CUDA_VISIBLE_DEVICES="$GPU_ID" "$@"
}

# The preflight validates model identity, manifests, prompt modes, and the sealed-Test gate.
run_gpu "$PYTHON" "$CLI" \
  --config "$CONFIG" \
  --config-sha256 "$CONFIG_SHA" \
  --mode preflight \
  2>&1 | tee -a "$LOG_PATH"

# A failed smoke stops this queue before any full-data optimizer update is consumed.
if [[ ! -f "$SMOKE_ROOT/smoke_report.json" && ! -f "$SMOKE_ROOT/training_smoke_report.json" ]]; then
  run_gpu "$PYTHON" "$CLI" \
    --config "$CONFIG" \
    --config-sha256 "$CONFIG_SHA" \
    --mode smoke \
    --output-dir "$SMOKE_ROOT" \
    2>&1 | tee -a "$LOG_PATH"
fi

COMPLETED_UPDATES=0
if [[ -f "$RUN_ROOT/trainer_state.json" ]]; then
  COMPLETED_UPDATES=$(jq -r '.optimizer_updates' "$RUN_ROOT/trainer_state.json")
fi
if [[ "$COMPLETED_UPDATES" -lt "$TOTAL_UPDATES" ]]; then
  run_gpu "$PYTHON" "$CLI" \
    --config "$CONFIG" \
    --config-sha256 "$CONFIG_SHA" \
    --mode train \
    --output-dir "$RUN_ROOT" \
    2>&1 | tee -a "$LOG_PATH"
fi

# Candidate metadata contains only Train/Calibration paths; Test cannot be selected here.
while IFS=$'\t' read -r CANDIDATE_ID CHECKPOINT REPORT; do
  if [[ -f "$REPORT" ]]; then
    continue
  fi
  OUTPUT_DIR=$(dirname "$REPORT")
  mkdir -p "$OUTPUT_DIR"
  run_gpu "$PYTHON" "$CLI" \
    --config "$CONFIG" \
    --config-sha256 "$CONFIG_SHA" \
    --mode calibration \
    --adapter "$CHECKPOINT" \
    --output-dir "$OUTPUT_DIR" \
    2>&1 | tee -a "$CALIBRATION_ROOT/${CANDIDATE_ID}.log"
done < <(jq -r '.selection.candidates[] | [.candidate_id, .checkpoint, .report] | @tsv' "$CONFIG")

run_gpu "$PYTHON" "$CLI" \
  --config "$CONFIG" \
  --config-sha256 "$CONFIG_SHA" \
  --mode select \
  2>&1 | tee -a "$LOG_PATH"

echo "external recipe completed: $RECIPE_ID"
