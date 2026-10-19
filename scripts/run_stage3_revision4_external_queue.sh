#!/usr/bin/env bash
set -euo pipefail

# Execute each frozen model serially so a mid-run OOM cannot invalidate the one-shot gate.
cd /home/remote/lichen/code/AgriMoE/AgriMoE

PYTHON=/home/remote/anaconda3/envs/GFM/bin/python
OUTPUT_ROOT=outputs/stage3_revision4_external_v1
LOG_ROOT=outputs/logs/stage3_revision4_external_v1
mkdir -p "${OUTPUT_ROOT}" "${LOG_ROOT}"

COMMON_ARGS=(
  --calibration-freeze outputs/stage3_revision4_formal_v1/calibration_candidate_freeze.json
  --calibration-freeze-sha256 bbfcc27807a837ac053741f92cea9e7cee5280627af1245e7d7b17e977ac8be6
  --holdout-aggregate outputs/stage3_revision4_holdout_v1/holdout_aggregate.json
  --holdout-aggregate-sha256 7233398cd6f952c632fad4bb7e1dcc6326bc53eb53e54779e110e9bdc246b8ed
  --qwen-model ../models/Qwen2.5-3B-Instruct
  --concept-vocabulary configs/concepts/agri_vqa_unified_v1.json
  --query-config configs/stage2/full_fused_text_query.json
  --stage2-trainable-checkpoint outputs/stage2_formal_v1/formal_stage2b_revision3/runs/seed_20260804/isolated/checkpoint_trainable.pt
  --stage2-checkpoint-sha256 3e2b7beb876e5f2b1d158226ff33741056c9b75a0f985ad029f730914cd69e50
  --m2-parent-checkpoint outputs/stage3_revision2_formal_v1/seed_20260825/r2_m2_token_top2/checkpoint_trainable.pt
  --m2-parent-sha256 f70685319069771d2f36a60a7a49077dbf6f5db18e419a75d3428caabaf8ed34
  --external-cache outputs/cache/stage3_r4_external_semantic_v1.pt
  --external-cache-sha256 bcb801d510443d3a02eeef436866884106eac0dbaeee96d4a9b558873fd8b19f
  --manifest-lock outputs/stage3_revision4_external_data_v1/manifest_lock.json
  --manifest-lock-sha256 92264047d02c9a4b4424313f8294b259e50964e92b80079ca40f5e74dccffe08
  --model-config configs/stage3_revision4/r4_safe_semantic_top2.json
  --batch-size 4
  --max-new-tokens 64
)

run_model() {
  local role=$1
  local seed=$2
  local name=$3
  local checkpoint=${4:-}
  local checkpoint_sha=${5:-}
  local extra=()
  if [[ "${role}" == "R4" ]]; then
    extra=(
      --candidate-checkpoint "${checkpoint}"
      --candidate-checkpoint-sha256 "${checkpoint_sha}"
    )
  fi
  "${PYTHON}" scripts/evaluate_stage3_revision4_external.py \
    --model-role "${role}" \
    --seed "${seed}" \
    --output-dir "${OUTPUT_ROOT}/${name}" \
    "${COMMON_ARGS[@]}" \
    "${extra[@]}" 2>&1 | tee "${LOG_ROOT}/${name}.log"
}

run_model B0 20260861 b0_m2
run_model R4 20260861 seed_20260861 \
  outputs/stage3_revision4_formal_v1/seed_20260861/checkpoint_trainable.pt \
  ccf328c9f76db350ab5f4fb47cc869b12a341cf4a30780080326c0d8b5bca85c
run_model R4 20260862 seed_20260862 \
  outputs/stage3_revision4_formal_v1/seed_20260862/checkpoint_trainable.pt \
  a4b3d9d419620437cfbc2cf63da6b1aa0ee5cde0578627e6aeeff86e2e29e3cc
run_model R4 20260863 seed_20260863 \
  outputs/stage3_revision4_formal_v1/seed_20260863/checkpoint_trainable.pt \
  1c1d60d7ece8e7b322b3419328acb457a9545db52ed1fa6463fa46d302a7cca7

"${PYTHON}" scripts/aggregate_stage3_revision4_external.py \
  --seed-roots \
    "${OUTPUT_ROOT}/seed_20260861" \
    "${OUTPUT_ROOT}/seed_20260862" \
    "${OUTPUT_ROOT}/seed_20260863" \
  --baseline-root "${OUTPUT_ROOT}/b0_m2" \
  --calibration-freeze outputs/stage3_revision4_formal_v1/calibration_candidate_freeze.json \
  --calibration-freeze-sha256 bbfcc27807a837ac053741f92cea9e7cee5280627af1245e7d7b17e977ac8be6 \
  --holdout-aggregate outputs/stage3_revision4_holdout_v1/holdout_aggregate.json \
  --holdout-aggregate-sha256 7233398cd6f952c632fad4bb7e1dcc6326bc53eb53e54779e110e9bdc246b8ed \
  --output "${OUTPUT_ROOT}/external_aggregate.json" \
  2>&1 | tee "${LOG_ROOT}/aggregate.log"
