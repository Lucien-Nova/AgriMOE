#!/usr/bin/env bash
set -euo pipefail

# RSGPT has its own native environment and must run on one GPU.  This launcher
# never opens a Test/Holdout manifest; Calibration is a separate explicit step.
ROOT=/home/remote/lichen/code/AgriMoE/AgriMoE
PYTHON=/home/remote/anaconda3/envs/rsgpt_repro/bin/python
CONFIG="$ROOT/configs/formal_comparisons/stage2/rsgpt_track_b_adaptation_v1.json"
CONFIG_SHA=65ca62b800aa4aa31974403c3e79be2cc35bc0e78129eba036879fff7a4224bc
GPU_ID="${1:-3}"
OUTPUT_ROOT="$ROOT/outputs/formal_comparisons_v1/track_b"
SMOKE="$OUTPUT_ROOT/rsgpt_adaptation_smoke_v2"
TRAIN="$OUTPUT_ROOT/rsgpt_adaptation_seed20260891_v1"
LOG="$ROOT/logs/formal_comparisons_v1/track_b/rsgpt_adaptation_seed20260891_v1.log"

cd "$ROOT"
mkdir -p "$(dirname "$LOG")"
export CUDA_VISIBLE_DEVICES="$GPU_ID"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export RSGPT_BERT_MODEL="$ROOT/../models/baselines/runtime_dependencies/google-bert--bert-base-uncased"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$ROOT/../models/baselines/manual_uploads/stage2_vlm/rsgpt/RSGPT-main/RSGPT-main"

if [[ ! -f "$SMOKE/smoke_report.json" ]]; then
  "$PYTHON" scripts/run_rsgpt_track_b_adaptation.py \
    --config "$CONFIG" --config-sha256 "$CONFIG_SHA" \
    --mode smoke --output-dir "$SMOKE" 2>&1 | tee -a "$LOG"
fi

if [[ ! -f "$TRAIN/training_report.json" ]]; then
  RESUME=()
  if [[ -f "$TRAIN/trainer_state.json" ]]; then
    RESUME=(--resume)
  fi
  "$PYTHON" scripts/run_rsgpt_track_b_adaptation.py \
    --config "$CONFIG" --config-sha256 "$CONFIG_SHA" \
    --mode train --output-dir "$TRAIN" "${RESUME[@]}" 2>&1 | tee -a "$LOG"
fi

echo "RSGPT Track B adaptation training complete; Calibration remains explicit and Test-sealed."
