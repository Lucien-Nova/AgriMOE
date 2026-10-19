#!/usr/bin/env bash
set -euo pipefail

# Resume update 188 with BF16 compute and FP32 LoRA optimizer parameters.
ROOT=/home/remote/lichen/code/AgriMoE/AgriMoE
PYTHON=/home/remote/anaconda3/envs/rsgpt_repro/bin/python
SCORER=/home/remote/anaconda3/envs/GFM/bin/python
CONFIG="$ROOT/configs/formal_comparisons/stage2/rsgpt_track_b_adaptation_r6_fp32_lora_master_v1.json"
CONFIG_SHA=5ff0e87b1c4367dab96d6470d6dd2c0ab23eb11016f2bc114cd1f6cfe03c0798
GPU_ID="${1:-4}"
OUTPUT="$ROOT/outputs/formal_comparisons_v1/track_b/rsgpt_adaptation_seed20260891_v1"
SMOKE="$ROOT/outputs/formal_comparisons_v1/track_b/rsgpt_adaptation_r6_fp32_lora_smoke_v1"
CALIBRATION="$ROOT/outputs/formal_comparisons_v1/track_b/rsgpt_adaptation_seed20260891_calibration_v1"
LOG="$ROOT/logs/formal_comparisons_v1/track_b/rsgpt_adaptation_r6_fp32_lora_seed20260891_v1.log"
JOB="$ROOT/outputs/formal_comparisons_v1/external_native/calibration_job_v1.json"
DATA_CONFIG="$ROOT/configs/formal_comparisons/stage2/track_b_data_contract_v1.json"

cd "$ROOT"
export CUDA_VISIBLE_DEVICES="$GPU_ID"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export RSGPT_BERT_MODEL="$ROOT/../models/baselines/runtime_dependencies/google-bert--bert-base-uncased"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$ROOT/../models/baselines/manual_uploads/stage2_vlm/rsgpt/RSGPT-main/RSGPT-main"
mkdir -p "$(dirname "$LOG")" "$CALIBRATION"

# Refuse recovery from any state other than the audited finite update 188.
[[ "$(jq -r '.optimizer_updates' "$OUTPUT/trainer_state.json")" == "188" ]] || {
  echo "RSGPT repair requires optimizer update 188" >&2
  exit 3
}
[[ "$(sha256sum "$OUTPUT/checkpoint_update_0188/adapter_state.pt" | awk '{print $1}')" == "aed977abbe1d47f4a832923d5e412f38457ce15d558fab27dbc08d07c08fd8ab" ]] || exit 4
[[ "$(sha256sum "$OUTPUT/checkpoint_update_0188/optimizer_state.pt" | awk '{print $1}')" == "183f249d965bb18fd6b138cf406a26dcf90ae7c750ee9009d18322348ff40a0e" ]] || exit 4
[[ "$(sha256sum "$OUTPUT/checkpoint_update_0188/rng_state.pt" | awk '{print $1}')" == "7d4660c768f7ad2fb47d44a7a56b397d45caef82f44f41efa597b1eb80bbcc2e" ]] || exit 4

if [[ ! -f "$SMOKE/smoke_report.json" ]]; then
  "$PYTHON" scripts/run_rsgpt_track_b_adaptation.py \
    --config "$CONFIG" --config-sha256 "$CONFIG_SHA" \
    --mode smoke --output-dir "$SMOKE" 2>&1 | tee -a "$LOG"
fi

if [[ ! -f "$OUTPUT/training_report.json" ]]; then
  "$PYTHON" scripts/run_rsgpt_track_b_adaptation.py \
    --config "$CONFIG" --config-sha256 "$CONFIG_SHA" \
    --mode train --output-dir "$OUTPUT" --resume 2>&1 | tee -a "$LOG"
fi

if [[ ! -f "$CALIBRATION/calibration_report.json" ]]; then
  "$PYTHON" scripts/run_rsgpt_track_b_adaptation.py \
    --config "$CONFIG" --config-sha256 "$CONFIG_SHA" \
    --mode calibration --output-dir "$CALIBRATION" 2>&1 | tee -a "$LOG"
fi

# Replay native predictions through the same common scorer as every Track B model.
if [[ ! -f "$CALIBRATION/common_report/calibration_report.json" ]]; then
  export PYTHONPATH=.
  "$SCORER" scripts/score_external_native_calibration.py \
    --data-contract "$DATA_CONFIG" \
    --data-contract-sha256 496ff9f25eab8161501a2da51a64ca9ce85ed75bd221b838448e4d38808ff73a \
    --job "$JOB" --predictions "$CALIBRATION/predictions.jsonl" \
    --model-id rsgpt_reproduction_track_b --output-dir "$CALIBRATION/common_report" \
    2>&1 | tee -a "$LOG"
fi
echo "RSGPT Track B R6 FP32 LoRA-master repair and Calibration complete"
