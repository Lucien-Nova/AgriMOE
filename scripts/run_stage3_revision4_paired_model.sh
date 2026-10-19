#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 6 || $# -gt 7 ]]; then
  echo "usage: $0 DATASET PHASE MODEL_ROLE SEED GPU PROTOCOL_SHA [CANDIDATE_FREEZE_SHA]" >&2
  exit 2
fi

DATASET="$1"
PHASE="$2"
MODEL_ROLE="$3"
SEED="$4"
GPU_INDEX="$5"
PROTOCOL_SHA256="$6"
CANDIDATE_FREEZE_SHA256="${7:-}"
ROOT="/home/remote/lichen/code/AgriMoE/AgriMoE"
PYTHON="/home/remote/anaconda3/envs/GFM/bin/python"

case "$DATASET" in
  bigearthnet)
    OUTPUT_ROOT="outputs/stage3_revision4_bigearthnet_v1"
    CACHE="${OUTPUT_ROOT}/bigearthnet_paired_cache.pt"
    CACHE_SHA_FILE="${OUTPUT_ROOT}/cache.sha256"
    PROTOCOL_LOCK="${OUTPUT_ROOT}/protocol_lock.json"
    ;;
  whu_hi)
    OUTPUT_ROOT="outputs/stage3_revision4_whu_hi_v1"
    CACHE="${OUTPUT_ROOT}/whu_hi_paired_cache.pt"
    CACHE_SHA_FILE="${OUTPUT_ROOT}/cache.sha256"
    PROTOCOL_LOCK="${OUTPUT_ROOT}/protocol_lock.json"
    ;;
  *) echo "DATASET must be bigearthnet or whu_hi" >&2; exit 2 ;;
esac

if [[ ! -s "$ROOT/$CACHE_SHA_FILE" ]]; then
  echo "missing frozen cache SHA file: $CACHE_SHA_FILE" >&2
  exit 1
fi
CACHE_SHA256="$(tr -d '[:space:]' < "$ROOT/$CACHE_SHA_FILE")"

case "$MODEL_ROLE" in
  B0)
    MODEL_DIR="b0_m2"
    CANDIDATE_ARGS=()
    ;;
  R4)
    MODEL_DIR="seed_${SEED}"
    case "$SEED" in
      20260861) CHECKPOINT_SHA="ccf328c9f76db350ab5f4fb47cc869b12a341cf4a30780080326c0d8b5bca85c" ;;
      20260862) CHECKPOINT_SHA="a4b3d9d419620437cfbc2cf63da6b1aa0ee5cde0578627e6aeeff86e2e29e3cc" ;;
      20260863) CHECKPOINT_SHA="1c1d60d7ece8e7b322b3419328acb457a9545db52ed1fa6463fa46d302a7cca7" ;;
      *) echo "unregistered R4 Seed: $SEED" >&2; exit 2 ;;
    esac
    CANDIDATE_ARGS=(
      --candidate-checkpoint "outputs/stage3_revision4_formal_v1/seed_${SEED}/checkpoint_trainable.pt"
      --candidate-checkpoint-sha256 "$CHECKPOINT_SHA"
    )
    ;;
  *) echo "MODEL_ROLE must be B0 or R4" >&2; exit 2 ;;
esac

case "$PHASE" in
  calibration)
    OUTPUT="${OUTPUT_ROOT}/calibration/${MODEL_DIR}"
    SPECTRAL_ARGS=()
    ;;
  formal)
    if [[ -z "$CANDIDATE_FREEZE_SHA256" ]]; then
      echo "Formal phase requires CANDIDATE_FREEZE_SHA" >&2
      exit 2
    fi
    OUTPUT="${OUTPUT_ROOT}/formal/${MODEL_DIR}"
    SPECTRAL_ARGS=(
      --spectral-candidate-freeze "${OUTPUT_ROOT}/calibration_candidate_freeze.json"
      --spectral-candidate-freeze-sha256 "$CANDIDATE_FREEZE_SHA256"
    )
    ;;
  *) echo "PHASE must be calibration or formal" >&2; exit 2 ;;
esac

cd "$ROOT"
if [[ -e "$OUTPUT" ]]; then
  echo "refusing repeated paired evaluation: $OUTPUT" >&2
  exit 1
fi
export CUDA_VISIBLE_DEVICES="$GPU_INDEX"
export PYTHONPATH="$ROOT"
exec "$PYTHON" scripts/evaluate_stage3_revision4_paired_spectral.py \
  --phase "$PHASE" \
  --model-role "$MODEL_ROLE" \
  --seed "$SEED" \
  "${CANDIDATE_ARGS[@]}" \
  --r4-calibration-freeze outputs/stage3_revision4_formal_v1/calibration_candidate_freeze.json \
  --r4-calibration-freeze-sha256 bbfcc27807a837ac053741f92cea9e7cee5280627af1245e7d7b17e977ac8be6 \
  --protocol-lock "$PROTOCOL_LOCK" \
  --protocol-lock-sha256 "$PROTOCOL_SHA256" \
  "${SPECTRAL_ARGS[@]}" \
  --qwen-model ../models/Qwen2.5-3B-Instruct \
  --concept-vocabulary configs/concepts/agri_vqa_unified_v1.json \
  --query-config configs/stage2/full_fused_text_query.json \
  --stage2-trainable-checkpoint outputs/stage2_formal_v1/formal_stage2b_revision3/runs/seed_20260804/isolated/checkpoint_trainable.pt \
  --stage2-checkpoint-sha256 3e2b7beb876e5f2b1d158226ff33741056c9b75a0f985ad029f730914cd69e50 \
  --m2-parent-checkpoint outputs/stage3_revision2_formal_v1/seed_20260825/r2_m2_token_top2/checkpoint_trainable.pt \
  --m2-parent-sha256 f70685319069771d2f36a60a7a49077dbf6f5db18e419a75d3428caabaf8ed34 \
  --cache "$CACHE" \
  --cache-sha256 "$CACHE_SHA256" \
  --model-config configs/stage3_revision4/r4_safe_semantic_top2.json \
  --output-dir "$OUTPUT" \
  --batch-size 2 \
  --max-new-tokens 16
