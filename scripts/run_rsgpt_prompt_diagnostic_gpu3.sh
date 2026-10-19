#!/usr/bin/env bash
set -euo pipefail

# Run only the preregistered reference-free Calibration diagnostic on GPU3.
ROOT=/home/remote/lichen/code/AgriMoE
CODE="$ROOT/AgriMoE"
CONFIG="$CODE/configs/formal_comparisons/stage2/rsgpt_prompt_diagnostic_v1.json"
CONFIG_SHA=8ed34f8a8bef58248ae21d6286339d40a2a02769fe311b131c62b39fe8663515
MODEL_CONFIG="$CODE/configs/formal_comparisons/stage2/rsgpt_reproduction_inference_smoke_v1.yaml"
MODEL_CONFIG_SHA=cd2d9904954c9e1242a55fb517ade87e9941a1c95196ff3b58366ffba3435b76
CHECKPOINT="$CODE/outputs/formal_comparisons_v1/reproduction_formal/rsgpt/20260812102/checkpoint_4.pth"
CHECKPOINT_SHA=9cf73308a153fdf0c317baf959cc726101153032c2996ce4c3e85be13547ceec
RSGPT=/home/remote/anaconda3/envs/rsgpt_repro/bin/python
GFM=/home/remote/anaconda3/envs/GFM/bin/python

cd "$CODE"
if [[ "$(sha256sum "$CONFIG" | awk '{print $1}')" != "$CONFIG_SHA" ]]; then
  echo "RSGPT prompt diagnostic config drifted" >&2
  exit 2
fi
WORKER=$(jq -r '.registered_worker.path' "$CONFIG")
WORKER_SHA=$(jq -r '.registered_worker.sha256' "$CONFIG")
if [[ "$(sha256sum "$WORKER" | awk '{print $1}')" != "$WORKER_SHA" ]]; then
  echo "RSGPT prompt diagnostic worker drifted" >&2
  exit 3
fi
JOB=$(jq -r '.outputs.job' "$CONFIG")
JOB_SHA=$(sha256sum "$JOB" | awk '{print $1}')
OUTPUT=$(jq -r '.outputs.official_direct_predictions' "$CONFIG")
LOG="logs/formal_comparisons_v1/external_native/rsgpt_prompt_diagnostic_v1.log"
mkdir -p "$(dirname "$LOG")"

export CUDA_VISIBLE_DEVICES=3
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$ROOT/models/baselines/manual_uploads/stage2_vlm/rsgpt/RSGPT-main/RSGPT-main"
export RSGPT_BERT_MODEL="$ROOT/models/baselines/runtime_dependencies/google-bert--bert-base-uncased"
"$RSGPT" "$WORKER" \
  --job "$JOB" \
  --job-sha256 "$JOB_SHA" \
  --config "$MODEL_CONFIG" \
  --config-sha256 "$MODEL_CONFIG_SHA" \
  --checkpoint "$CHECKPOINT" \
  --checkpoint-sha256 "$CHECKPOINT_SHA" \
  --output "$OUTPUT" \
  --prompt-mode official_direct \
  2>&1 | tee -a "$LOG"

# Analysis uses only prompt text and predictions; no reference answer is loaded.
export PYTHONPATH=.
"$GFM" scripts/analyze_rsgpt_prompt_diagnostic.py \
  --config "$CONFIG" \
  --config-sha256 "$CONFIG_SHA" \
  2>&1 | tee -a "$LOG"
