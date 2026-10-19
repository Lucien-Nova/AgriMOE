#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 5 || $# -gt 6 ]]; then
  echo "usage: $0 PHASE MODEL_ROLE SEED GPU_INDEX PROTOCOL_LOCK_SHA256 [SPECTRAL_FREEZE_SHA256]" >&2
  exit 2
fi

PHASE="$1"
MODEL_ROLE="$2"
SEED="$3"
GPU_INDEX="$4"
PROTOCOL_SHA256="$5"
SPECTRAL_FREEZE_SHA256="${6:-}"
ROOT="/home/remote/lichen/code/AgriMoE/AgriMoE"
PYTHON="/home/remote/anaconda3/envs/GFM/bin/python"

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
      *) echo "unregistered R4 SICKLE Seed: $SEED" >&2; exit 2 ;;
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
    OUTPUT="outputs/stage3_revision4_sickle_v1/calibration/${MODEL_DIR}"
    SPECTRAL_ARGS=()
    ;;
  formal)
    if [[ -z "$SPECTRAL_FREEZE_SHA256" ]]; then
      echo "formal phase requires SPECTRAL_FREEZE_SHA256" >&2
      exit 2
    fi
    OUTPUT="outputs/stage3_revision4_sickle_v1/official_val/${MODEL_DIR}"
    SPECTRAL_ARGS=(
      --spectral-candidate-freeze outputs/stage3_revision4_sickle_v1/calibration_candidate_freeze_permutation_v2.json
      --spectral-candidate-freeze-sha256 "$SPECTRAL_FREEZE_SHA256"
    )
    ;;
  *) echo "PHASE must be calibration or formal" >&2; exit 2 ;;
esac

cd "$ROOT"
if [[ -e "$OUTPUT" ]]; then
  echo "refusing repeated SICKLE evaluation: $OUTPUT" >&2
  exit 1
fi
export CUDA_VISIBLE_DEVICES="$GPU_INDEX"
export PYTHONPATH="$ROOT"
exec "$PYTHON" scripts/evaluate_stage3_revision4_sickle.py \
  --phase "$PHASE" \
  --model-role "$MODEL_ROLE" \
  --seed "$SEED" \
  "${CANDIDATE_ARGS[@]}" \
  --r4-calibration-freeze outputs/stage3_revision4_formal_v1/calibration_candidate_freeze.json \
  --r4-calibration-freeze-sha256 bbfcc27807a837ac053741f92cea9e7cee5280627af1245e7d7b17e977ac8be6 \
  --protocol-lock outputs/stage3_revision4_sickle_v1/protocol_lock.json \
  --protocol-lock-sha256 "$PROTOCOL_SHA256" \
  "${SPECTRAL_ARGS[@]}" \
  --qwen-model ../models/Qwen2.5-3B-Instruct \
  --concept-vocabulary configs/concepts/agri_vqa_unified_v1.json \
  --query-config configs/stage2/full_fused_text_query.json \
  --stage2-trainable-checkpoint outputs/stage2_formal_v1/formal_stage2b_revision3/runs/seed_20260804/isolated/checkpoint_trainable.pt \
  --stage2-checkpoint-sha256 3e2b7beb876e5f2b1d158226ff33741056c9b75a0f985ad029f730914cd69e50 \
  --m2-parent-checkpoint outputs/stage3_revision2_formal_v1/seed_20260825/r2_m2_token_top2/checkpoint_trainable.pt \
  --m2-parent-sha256 f70685319069771d2f36a60a7a49077dbf6f5db18e419a75d3428caabaf8ed34 \
  --sickle-cache outputs/stage3_sickle_internal_protocol_v1/train_calibration_test_cache.pt \
  --sickle-cache-sha256 0550887f893d37b68281ec4b7c11171d8b2abc8579b3d1948bebbfe748e7eb8e \
  --model-config configs/stage3_revision4/r4_safe_semantic_top2.json \
  --output-dir "$OUTPUT" \
  --batch-size 2 \
  --max-new-tokens 16
