#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 4 ]]; then
  echo "usage: $0 MODEL_ROLE SEED GPU_INDEX HOLDOUT_CACHE_SHA256" >&2
  exit 2
fi

MODEL_ROLE="$1"
SEED="$2"
GPU_INDEX="$3"
CACHE_SHA256="$4"
ROOT="/home/remote/lichen/code/AgriMoE/AgriMoE"
PYTHON="/home/remote/anaconda3/envs/GFM/bin/python"
FREEZE_SHA256="bbfcc27807a837ac053741f92cea9e7cee5280627af1245e7d7b17e977ac8be6"

case "$MODEL_ROLE" in
  B0)
    OUTPUT="outputs/stage3_revision4_holdout_v1/b0_m2"
    CANDIDATE_ARGS=()
    ;;
  R4)
    OUTPUT="outputs/stage3_revision4_holdout_v1/seed_${SEED}"
    case "$SEED" in
      20260861) CHECKPOINT_SHA="ccf328c9f76db350ab5f4fb47cc869b12a341cf4a30780080326c0d8b5bca85c" ;;
      20260862) CHECKPOINT_SHA="a4b3d9d419620437cfbc2cf63da6b1aa0ee5cde0578627e6aeeff86e2e29e3cc" ;;
      20260863) CHECKPOINT_SHA="1c1d60d7ece8e7b322b3419328acb457a9545db52ed1fa6463fa46d302a7cca7" ;;
      *) echo "unregistered R4 Holdout Seed: $SEED" >&2; exit 2 ;;
    esac
    CANDIDATE_ARGS=(
      --candidate-checkpoint "outputs/stage3_revision4_formal_v1/seed_${SEED}/checkpoint_trainable.pt"
      --candidate-checkpoint-sha256 "$CHECKPOINT_SHA"
    )
    ;;
  *) echo "MODEL_ROLE must be B0 or R4" >&2; exit 2 ;;
esac

cd "$ROOT"
if [[ -e "$OUTPUT" ]]; then
  echo "refusing repeated Holdout evaluation: $OUTPUT" >&2
  exit 1
fi
export CUDA_VISIBLE_DEVICES="$GPU_INDEX"
export PYTHONPATH="$ROOT"
exec "$PYTHON" scripts/evaluate_stage3_revision4_holdout.py \
  --model-role "$MODEL_ROLE" \
  --seed "$SEED" \
  "${CANDIDATE_ARGS[@]}" \
  --calibration-freeze outputs/stage3_revision4_formal_v1/calibration_candidate_freeze.json \
  --calibration-freeze-sha256 "$FREEZE_SHA256" \
  --qwen-model ../models/Qwen2.5-3B-Instruct \
  --concept-vocabulary configs/concepts/agri_vqa_unified_v1.json \
  --query-config configs/stage2/full_fused_text_query.json \
  --stage2-trainable-checkpoint outputs/stage2_formal_v1/formal_stage2b_revision3/runs/seed_20260804/isolated/checkpoint_trainable.pt \
  --stage2-checkpoint-sha256 3e2b7beb876e5f2b1d158226ff33741056c9b75a0f985ad029f730914cd69e50 \
  --m2-parent-checkpoint outputs/stage3_revision2_formal_v1/seed_20260825/r2_m2_token_top2/checkpoint_trainable.pt \
  --m2-parent-sha256 f70685319069771d2f36a60a7a49077dbf6f5db18e419a75d3428caabaf8ed34 \
  --holdout-cache outputs/cache/stage3_r4_independent_holdout6000.pt \
  --holdout-cache-sha256 "$CACHE_SHA256" \
  --manifest-lock outputs/stage3_revision4_data_v2/manifest_lock.json \
  --manifest-lock-sha256 de48ca6b1f06af036ae758e387e99e79c703c9c77390e2bb325fc87e08d964fc \
  --model-config configs/stage3_revision4/r4_safe_semantic_top2.json \
  --output-dir "$OUTPUT" \
  --batch-size 4 \
  --generation-samples 6000 \
  --max-new-tokens 64
