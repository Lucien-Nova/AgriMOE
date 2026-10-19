#!/usr/bin/env bash
set -euo pipefail

# Evaluate all four immutable native adaptation checkpoints on Calibration only.
if [[ $# -lt 1 || $# -gt 2 ]]; then
  echo "usage: $0 {skyeyegpt|agrichat} [GPU_ID]" >&2
  exit 2
fi

ROOT=/home/remote/lichen/code/AgriMoE
CODE="$ROOT/AgriMoE"
MODEL="$1"
GPU_ID="${2:-0}"
JOB="$CODE/outputs/formal_comparisons_v1/external_native/calibration_job_v1.json"
JOB_SHA=816d10ce1d962eb1a62f53005c2a7334a224cc389dee97eedbff98a7699751e2
DATA_CONFIG="$CODE/configs/formal_comparisons/stage2/track_b_data_contract_v1.json"
DATA_SHA=496ff9f25eab8161501a2da51a64ca9ce85ed75bd221b838448e4d38808ff73a
SCORER=/home/remote/anaconda3/envs/GFM/bin/python

case "$MODEL" in
  skyeyegpt)
    MODEL_ID=skyeyegpt
    PYTHON=/home/remote/lichen/code/AgriMoE/.venvs/skyeye/bin/python
    CONFIG="$CODE/configs/formal_comparisons/stage2/external_native_skyeyegpt_track_c_v1.json"
    CONFIG_SHA=fcc37f9f03fd45715609e4f60f11e3484a25b6be93eb59f641d4c29b16113445
    TRAIN_ROOT="$CODE/outputs/formal_comparisons_v1/external_native_adaptation/skyeyegpt_u0_seed20260891_v1"
    CAL_ROOT="$CODE/outputs/formal_comparisons_v1/external_native_adaptation/skyeyegpt_u0_seed20260891_calibration_v1"
    ADAPTER_NAME=adaptation.pt
    export PYTHONPATH="$ROOT/third_party/baselines/stage2_vlm/minigpt4_skyeye_clean:$CODE"
    ;;
  agrichat)
    MODEL_ID=agrichat_7b
    PYTHON=/home/remote/lichen/code/AgriMoE/.venvs/agrichat/bin/python
    CONFIG="$CODE/configs/formal_comparisons/stage2/external_native_agrichat_track_c_v1.json"
    CONFIG_SHA=62f29dc4fa856993944b1922048e5396eef3ed07431a29881a7272821f47b1c4
    TRAIN_ROOT="$CODE/outputs/formal_comparisons_v1/external_native_adaptation/agrichat_u0_seed20260891_v1"
    CAL_ROOT="$CODE/outputs/formal_comparisons_v1/external_native_adaptation/agrichat_u0_seed20260891_calibration_v1"
    ADAPTER_NAME=adapter_model.safetensors
    export PYTHONPATH="$CODE"
    ;;
  *)
    echo "unknown native adaptation model: $MODEL" >&2
    exit 2
    ;;
esac

cd "$CODE"
export CUDA_VISIBLE_DEVICES="$GPU_ID"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$CAL_ROOT"

if [[ ! -f "$TRAIN_ROOT/trainer_state.json" ]] || [[ "$(jq -r '.complete // false' "$TRAIN_ROOT/trainer_state.json")" != "true" ]]; then
  echo "native adaptation training is not complete: $TRAIN_ROOT" >&2
  exit 3
fi

for EPOCH in 01 02 03 04; do
  CHECKPOINT="$TRAIN_ROOT/checkpoint_epoch_${EPOCH}"
  ADAPTER="$CHECKPOINT/$ADAPTER_NAME"
  OUTPUT="$CAL_ROOT/epoch_${EPOCH}"
  PREDICTIONS="$OUTPUT/predictions.jsonl"
  REPORT="$OUTPUT/report/calibration_report.json"
  LOG="$CAL_ROOT/epoch_${EPOCH}.log"
  [[ -f "$ADAPTER" ]] || { echo "missing adapter: $ADAPTER" >&2; exit 4; }
  ADAPTER_SHA=$(sha256sum "$ADAPTER" | awk '{print $1}')
  mkdir -p "$OUTPUT"

  # The one-record smoke validates native checkpoint loading without consuming Test.
  if [[ ! -f "$OUTPUT/smoke.jsonl" ]]; then
    "$PYTHON" scripts/predict_native_adapted_calibration.py \
      --model-id "$MODEL_ID" --job "$JOB" --job-sha256 "$JOB_SHA" \
      --config "$CONFIG" --config-sha256 "$CONFIG_SHA" \
      --adapter-checkpoint "$CHECKPOINT" --adapter-sha256 "$ADAPTER_SHA" \
      --output "$OUTPUT/smoke.jsonl" --limit 1 2>&1 | tee -a "$LOG"
  fi
  if [[ ! -f "$REPORT" ]]; then
    "$PYTHON" scripts/predict_native_adapted_calibration.py \
      --model-id "$MODEL_ID" --job "$JOB" --job-sha256 "$JOB_SHA" \
      --config "$CONFIG" --config-sha256 "$CONFIG_SHA" \
      --adapter-checkpoint "$CHECKPOINT" --adapter-sha256 "$ADAPTER_SHA" \
      --output "$PREDICTIONS" 2>&1 | tee -a "$LOG"
    "$SCORER" scripts/score_external_native_calibration.py \
      --data-contract "$DATA_CONFIG" --data-contract-sha256 "$DATA_SHA" \
      --job "$JOB" --predictions "$PREDICTIONS" --model-id "$MODEL_ID" \
      --output-dir "$OUTPUT/report" 2>&1 | tee -a "$LOG"
  fi
done

"$SCORER" scripts/select_native_adaptation_checkpoint.py \
  --model-id "$MODEL_ID" --calibration-root "$CAL_ROOT" \
  --training-root "$TRAIN_ROOT" --output "$CAL_ROOT/checkpoint_selection.json" \
  2>&1 | tee -a "$CAL_ROOT/selection.log"
echo "native adaptation Calibration complete: $MODEL_ID"
