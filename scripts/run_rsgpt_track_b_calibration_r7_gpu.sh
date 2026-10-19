#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/remote/lichen/code/AgriMoE/AgriMoE
PYTHON=/home/remote/anaconda3/envs/rsgpt_repro/bin/python
SCORER=/home/remote/anaconda3/envs/GFM/bin/python
CONFIG="$ROOT/configs/formal_comparisons/stage2/rsgpt_track_b_calibration_r7_cached_generation_v1.json"
CONFIG_SHA=4637c7ad8d09f4e66a16e62483fa1b145bdf98ed708b850c891b87889630bb76
GPU_ID="${1:-0}"
SMOKE="$ROOT/outputs/formal_comparisons_v1/track_b/rsgpt_adaptation_seed20260891_calibration_r7_smoke_v1"
CALIBRATION="$ROOT/outputs/formal_comparisons_v1/track_b/rsgpt_adaptation_seed20260891_calibration_v1"
COMMON_REPORT="$CALIBRATION/common_report"
LOG="$ROOT/logs/formal_comparisons_v1/track_b/rsgpt_calibration_r7_cached_generation_v1.log"
JOB="$ROOT/outputs/formal_comparisons_v1/external_native/calibration_job_v1.json"
DATA_CONFIG="$ROOT/configs/formal_comparisons/stage2/track_b_data_contract_v1.json"

cd "$ROOT"
export CUDA_VISIBLE_DEVICES="$GPU_ID"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export RSGPT_BERT_MODEL="$ROOT/../models/baselines/runtime_dependencies/google-bert--bert-base-uncased"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$ROOT/../models/baselines/manual_uploads/stage2_vlm/rsgpt/RSGPT-main/RSGPT-main"
mkdir -p "$(dirname "$LOG")" "$SMOKE" "$CALIBRATION"

# The smoke uses a separate registered directory so it cannot create a
# premature completion marker in the full Calibration output.
if [[ ! -f "$SMOKE/calibration_report.json" ]]; then
  "$PYTHON" scripts/run_rsgpt_track_b_calibration_r7.py \
    --config "$CONFIG" --config-sha256 "$CONFIG_SHA" \
    --output-dir "$SMOKE" --limit 1 2>&1 | tee -a "$LOG"
fi

if [[ ! -f "$CALIBRATION/calibration_report.json" ]]; then
  "$PYTHON" scripts/run_rsgpt_track_b_calibration_r7.py \
    --config "$CONFIG" --config-sha256 "$CONFIG_SHA" \
    --output-dir "$CALIBRATION" 2>&1 | tee -a "$LOG"
fi

if [[ ! -f "$COMMON_REPORT/calibration_report.json" ]]; then
  export PYTHONPATH=.
  "$SCORER" scripts/score_external_native_calibration.py \
    --data-contract "$DATA_CONFIG" \
    --data-contract-sha256 496ff9f25eab8161501a2da51a64ca9ce85ed75bd221b838448e4d38808ff73a \
    --job "$JOB" --predictions "$CALIBRATION/predictions.jsonl" \
    --model-id rsgpt_reproduction_track_b --output-dir "$COMMON_REPORT" \
    2>&1 | tee -a "$LOG"
fi

echo "RSGPT Track B R7 Calibration and common scoring complete"
