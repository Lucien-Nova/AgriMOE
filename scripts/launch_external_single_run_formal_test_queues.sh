#!/usr/bin/env bash
set -euo pipefail

# Continue the five frozen single-run external baselines on their registered
# GPU UUIDs. Existing one-record smoke outputs are immutable Test prefixes.
ROOT=/home/remote/lichen/code/AgriMoE/AgriMoE
LOCK=configs/formal_comparisons/stage2/external_single_run_formal_test_v1.json
LOCK_SHA=182522bd652a841d247cf7b7902449904e05a28b8181bec43f635bfab4055ba4
GFM_PYTHON=/home/remote/anaconda3/envs/GFM/bin/python
SKYEYE_PYTHON=/home/remote/lichen/code/AgriMoE/.venvs/skyeye/bin/python
RSGPT_PYTHON=/home/remote/anaconda3/envs/rsgpt_repro/bin/python
LOG_DIR="$ROOT/logs/external_single_run_formal_test_v1"

GPU2_UUID=GPU-dbb4587e-0877-e8d9-dd1c-a1745db5d1f0
GPU3_UUID=GPU-7908f748-7881-e0b3-8f8a-2072cefa1d75
GPU4_UUID=GPU-a680361b-b871-e0f3-0e03-2e317749d1b6

mkdir -p "$LOG_DIR"
cd "$ROOT"

run_gfm_model() {
  local model_id="$1"
  local gpu_uuid="$2"
  local log="$LOG_DIR/${model_id}_formal_test.log"
  echo "[$(date --iso-8601=seconds)] starting $model_id on $gpu_uuid" | tee -a "$log"
  env CUDA_VISIBLE_DEVICES="$gpu_uuid" \
    PYTHONUNBUFFERED=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    "$GFM_PYTHON" -m scripts.run_external_single_run_formal_test \
      --mode run --lock "$LOCK" --sha256 "$LOCK_SHA" \
      --model-id "$model_id" 2>&1 | tee -a "$log"
  "$GFM_PYTHON" -m scripts.run_external_single_run_formal_test \
    --mode finalize --lock "$LOCK" --sha256 "$LOCK_SHA" \
    --model-id "$model_id" 2>&1 | tee -a "$log"
  echo "[$(date --iso-8601=seconds)] completed $model_id" | tee -a "$log"
}

run_agrichat() {
  local log="$LOG_DIR/agrichat_7b_formal_test.log"
  echo "[$(date --iso-8601=seconds)] starting agrichat_7b on $GPU4_UUID" | tee -a "$log"
  env CUDA_VISIBLE_DEVICES="$GPU4_UUID" \
    PYTHONUNBUFFERED=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    "$GFM_PYTHON" - <<'PY' 2>&1 | tee -a "$log"
import runpy
import sys

import timm.data

# Transformers 4.54 enumerates Gemma3n while importing OneVision. The shared
# GFM environment has timm 0.6.13, so expose the two discovery-only symbols
# used by that import without modifying the environment or inference model.
if not hasattr(timm.data, "ImageNetInfo"):
    timm.data.ImageNetInfo = type("ImageNetInfo", (), {})
if not hasattr(timm.data, "infer_imagenet_subset"):
    timm.data.infer_imagenet_subset = lambda *args, **kwargs: None

sys.argv = [
    "scripts.run_external_single_run_formal_test",
    "--mode",
    "run",
    "--lock",
    "configs/formal_comparisons/stage2/external_single_run_formal_test_v1.json",
    "--sha256",
    "182522bd652a841d247cf7b7902449904e05a28b8181bec43f635bfab4055ba4",
    "--model-id",
    "agrichat_7b",
]
runpy.run_module("scripts.run_external_single_run_formal_test", run_name="__main__")
PY
  "$GFM_PYTHON" -m scripts.run_external_single_run_formal_test \
    --mode finalize --lock "$LOCK" --sha256 "$LOCK_SHA" \
    --model-id agrichat_7b 2>&1 | tee -a "$log"
  echo "[$(date --iso-8601=seconds)] completed agrichat_7b" | tee -a "$log"
}

run_skyeye() {
  local log="$LOG_DIR/skyeyegpt_formal_test.log"
  echo "[$(date --iso-8601=seconds)] starting skyeyegpt on $GPU3_UUID" | tee -a "$log"
  env CUDA_VISIBLE_DEVICES="$GPU3_UUID" \
    PYTHONUNBUFFERED=1 \
    AGRIMOE_INFERENCE_ONLY=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    PYTHONPATH=/home/remote/lichen/code/AgriMoE/third_party/baselines/stage2_vlm/minigpt4_skyeye_clean:$ROOT \
    "$SKYEYE_PYTHON" -m scripts.run_external_single_run_formal_test \
      --mode run --lock "$LOCK" --sha256 "$LOCK_SHA" \
      --model-id skyeyegpt 2>&1 | tee -a "$log"
  "$GFM_PYTHON" -m scripts.run_external_single_run_formal_test \
    --mode finalize --lock "$LOCK" --sha256 "$LOCK_SHA" \
    --model-id skyeyegpt 2>&1 | tee -a "$log"
  echo "[$(date --iso-8601=seconds)] completed skyeyegpt" | tee -a "$log"
}

run_rsgpt() {
  local log="$LOG_DIR/rsgpt_reproduction_track_b_formal_test.log"
  echo "[$(date --iso-8601=seconds)] starting rsgpt_reproduction_track_b on $GPU2_UUID" | tee -a "$log"
  env CUDA_VISIBLE_DEVICES="$GPU2_UUID" \
    PYTHONUNBUFFERED=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    RSGPT_BERT_MODEL=/home/remote/lichen/code/AgriMoE/models/baselines/runtime_dependencies/google-bert--bert-base-uncased \
    PYTHONPATH=$ROOT:/home/remote/lichen/code/AgriMoE/models/baselines/manual_uploads/stage2_vlm/rsgpt/RSGPT-main/RSGPT-main \
    "$RSGPT_PYTHON" -m scripts.run_external_single_run_formal_test \
      --mode run --lock "$LOCK" --sha256 "$LOCK_SHA" \
      --model-id rsgpt_reproduction_track_b 2>&1 | tee -a "$log"
  "$GFM_PYTHON" -m scripts.run_external_single_run_formal_test \
    --mode finalize --lock "$LOCK" --sha256 "$LOCK_SHA" \
    --model-id rsgpt_reproduction_track_b 2>&1 | tee -a "$log"
  echo "[$(date --iso-8601=seconds)] completed rsgpt_reproduction_track_b" | tee -a "$log"
}

run_gpu2_lane() {
  run_gfm_model geochat_7b "$GPU2_UUID"
  run_rsgpt
}

run_gpu3_lane() {
  run_gfm_model skysensegpt_7b "$GPU3_UUID"
  run_skyeye
}

run_gpu4_lane() {
  run_agrichat
}

launch_lane() {
  local session="$1"
  local worker="$2"
  if tmux has-session -t "$session" 2>/dev/null; then
    echo "queue already active: $session"
    return
  fi
  tmux new-session -d -s "$session" \
    "cd '$ROOT' && bash scripts/launch_external_single_run_formal_test_queues.sh --worker '$worker'"
  echo "launched $session"
}

if [[ "${1:-}" == "--worker" ]]; then
  case "${2:-}" in
    gpu2) run_gpu2_lane ;;
    gpu3) run_gpu3_lane ;;
    gpu4) run_gpu4_lane ;;
    *) echo "unknown worker: ${2:-}" >&2; exit 2 ;;
  esac
  exit 0
fi

launch_lane external_single_formal_gpu2 gpu2
launch_lane external_single_formal_gpu3 gpu3
launch_lane external_single_formal_gpu4 gpu4
