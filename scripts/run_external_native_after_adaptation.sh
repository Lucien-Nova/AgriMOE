#!/usr/bin/env bash
set -euo pipefail

# Start one best-weight native Calibration only after its GPU lane completed all
# registered adaptation recipes. No Test or Independent-Holdout path is accepted.
if [[ $# -ne 1 ]]; then
  echo "usage: $0 {agrichat|skyeyegpt|rsgpt}" >&2
  exit 2
fi

ROOT=/home/remote/lichen/code/AgriMoE
CODE="$ROOT/AgriMoE"
JOB="$CODE/outputs/formal_comparisons_v1/external_native/calibration_job_v1.json"
JOB_SHA=816d10ce1d962eb1a62f53005c2a7334a224cc389dee97eedbff98a7699751e2
DATA_CONFIG="$CODE/configs/formal_comparisons/stage2/track_b_data_contract_v1.json"
DATA_SHA=496ff9f25eab8161501a2da51a64ca9ce85ed75bd221b838448e4d38808ff73a
GFM=/home/remote/anaconda3/envs/GFM/bin/python
AGRICHAT=/home/remote/lichen/code/AgriMoE/.venvs/agrichat/bin/python

case "$1" in
  agrichat)
    GPU=1
    UPSTREAM_SESSION=external_u1_llava_gpu1
    UPSTREAM_MARKER="$CODE/outputs/formal_comparisons_v1/external_upper/llava_u1_seed20260891_calibration_v1/checkpoint_selection.json"
    MODEL_ID=agrichat_7b
    SMOKE="$CODE/outputs/formal_comparisons_v1/external_native/agrichat_calibration_smoke_v1.jsonl"
    PREDICTIONS="$CODE/outputs/formal_comparisons_v1/external_native/agrichat_calibration_predictions_v1.jsonl"
    REPORT="$CODE/outputs/formal_comparisons_v1/external_native/agrichat_calibration_v1"
    WORKER=(
      "$AGRICHAT" scripts/predict_agrichat_native_calibration.py
      --job "$JOB"
      --job-sha256 "$JOB_SHA"
      --base-model "$ROOT/models/baselines/runtime_dependencies/llava-hf--llava-onevision-qwen2-7b-ov-hf"
      --adapter "$ROOT/models/baselines/manual_uploads/stage2_vlm/agrichat_7b/AgriChat_weight"
      --adapter-sha256 c82cc6bfbff612dcd72e28c6365e2bf680cfdad59de50b27673f1e2de4c91896
    )
    ;;
  skyeyegpt)
    GPU=2
    UPSTREAM_SESSION=external_u0_geo_sky_gpu2
    UPSTREAM_MARKER="$CODE/outputs/formal_comparisons_v1/external_upper/skysense_u0_seed20260891_calibration_v1/checkpoint_selection.json"
    MODEL_ID=skyeyegpt
    SMOKE="$CODE/outputs/formal_comparisons_v1/external_native/skyeyegpt_calibration_smoke_v1.jsonl"
    PREDICTIONS="$CODE/outputs/formal_comparisons_v1/external_native/skyeyegpt_calibration_predictions_v1.jsonl"
    REPORT="$CODE/outputs/formal_comparisons_v1/external_native/skyeyegpt_calibration_v1"
    WORKER=(
      /home/remote/lichen/code/AgriMoE/.venvs/skyeye/bin/python
      scripts/predict_skyeyegpt_native_calibration.py
      --job "$JOB"
      --job-sha256 "$JOB_SHA"
      --config "$CODE/configs/formal_comparisons/stage2/skyeyegpt_native_calibration_v1.yaml"
      --config-sha256 560a9fa90995a8c52da58a882cf06768f55e2345c7ba190b2b863095f12e33c8
      --checkpoint "$ROOT/models/baselines/manual_uploads/stage2_vlm/skyeyegpt/SkyEyeGPT/SkyEyeGPT.pth"
      --checkpoint-sha256 946fc97784d2ff554deb076088e890b3e60c2d6d9af7327a38262f3a0e610f1f
    )
    ;;
  rsgpt)
    GPU=4
    UPSTREAM_SESSION=external_u1_qwen_gpu4
    UPSTREAM_MARKER="$CODE/outputs/formal_comparisons_v1/external_upper/agrillava_u0_seed20260891_calibration_v1/checkpoint_selection.json"
    MODEL_ID=rsgpt_reproduction
    SMOKE="$CODE/outputs/formal_comparisons_v1/external_native/rsgpt_calibration_smoke_v1.jsonl"
    PREDICTIONS="$CODE/outputs/formal_comparisons_v1/external_native/rsgpt_calibration_predictions_v1.jsonl"
    REPORT="$CODE/outputs/formal_comparisons_v1/external_native/rsgpt_calibration_v1"
    WORKER=(
      /home/remote/anaconda3/envs/rsgpt_repro/bin/python
      scripts/predict_rsgpt_native_calibration.py
      --job "$JOB"
      --job-sha256 "$JOB_SHA"
      --config "$CODE/configs/formal_comparisons/stage2/rsgpt_reproduction_inference_smoke_v1.yaml"
      --config-sha256 cd2d9904954c9e1242a55fb517ade87e9941a1c95196ff3b58366ffba3435b76
      --checkpoint "$CODE/outputs/formal_comparisons_v1/reproduction_formal/rsgpt/20260812102/checkpoint_4.pth"
      --checkpoint-sha256 9cf73308a153fdf0c317baf959cc726101153032c2996ce4c3e85be13547ceec
    )
    ;;
  *)
    echo "unknown native model: $1" >&2
    exit 2
    ;;
esac

cd "$CODE"
# Explicit overrides let an operator consume a different idle GPU without
# changing any model, data, prompt, checkpoint, or scoring identity.
GPU=${AGRIMOE_NATIVE_GPU_OVERRIDE:-$GPU}
if [[ "${AGRIMOE_NATIVE_SKIP_UPSTREAM:-0}" != "1" ]]; then
  while tmux has-session -t "$UPSTREAM_SESSION" 2>/dev/null; do
    echo "[$(date --iso-8601=seconds)] waiting for $UPSTREAM_SESSION"
    sleep 60
  done
  if [[ ! -f "$UPSTREAM_MARKER" ]]; then
    echo "upstream lane exited without its selection marker: $UPSTREAM_MARKER" >&2
    exit 3
  fi
else
  echo "[$(date --iso-8601=seconds)] upstream wait bypassed for idle GPU $GPU"
fi

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES="$GPU"
if [[ "$MODEL_ID" == "skyeyegpt" ]]; then
  export PYTHONPATH="$ROOT/third_party/baselines/stage2_vlm/minigpt4_skyeye_clean"
elif [[ "$MODEL_ID" == "rsgpt_reproduction" ]]; then
  export PYTHONPATH="$ROOT/models/baselines/manual_uploads/stage2_vlm/rsgpt/RSGPT-main/RSGPT-main"
  export RSGPT_BERT_MODEL="$ROOT/models/baselines/runtime_dependencies/google-bert--bert-base-uncased"
else
  export PYTHONPATH=.
fi

mkdir -p "$CODE/logs/formal_comparisons_v1/external_native"
if [[ ! -f "$SMOKE" ]]; then
  "${WORKER[@]}" --output "$SMOKE" --limit 1 \
    2>&1 | tee -a "$CODE/logs/formal_comparisons_v1/external_native/${MODEL_ID}.log"
fi
"${WORKER[@]}" --output "$PREDICTIONS" \
  2>&1 | tee -a "$CODE/logs/formal_comparisons_v1/external_native/${MODEL_ID}.log"

# Scoring returns to the common GFM environment after the native model releases GPU memory.
export PYTHONPATH=.
if [[ ! -f "$REPORT/calibration_report.json" ]]; then
  "$GFM" scripts/score_external_native_calibration.py \
    --data-contract "$DATA_CONFIG" \
    --data-contract-sha256 "$DATA_SHA" \
    --job "$JOB" \
    --predictions "$PREDICTIONS" \
    --model-id "$MODEL_ID" \
    --output-dir "$REPORT" \
    2>&1 | tee -a "$CODE/logs/formal_comparisons_v1/external_native/${MODEL_ID}.log"
fi
echo "native external Calibration complete: $MODEL_ID"
