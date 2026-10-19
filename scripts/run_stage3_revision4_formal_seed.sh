#!/usr/bin/env bash
set -euo pipefail

# One process owns one physical GPU; the model itself sees that device as cuda:0.
if [[ $# -ne 3 ]]; then
  echo "usage: $0 SEED GPU_INDEX CACHE_SHA256" >&2
  exit 2
fi

SEED="$1"
GPU_INDEX="$2"
CACHE_SHA256="$3"
ROOT="/home/remote/lichen/code/AgriMoE/AgriMoE"
PYTHON="/home/remote/anaconda3/envs/GFM/bin/python"
OUTPUT="outputs/stage3_revision4_formal_v1/seed_${SEED}"

cd "$ROOT"
if [[ -e "$OUTPUT" ]]; then
  echo "refusing to overwrite formal R4 output: $OUTPUT" >&2
  exit 1
fi

export CUDA_VISIBLE_DEVICES="$GPU_INDEX"
export PYTHONPATH="$ROOT"
exec "$PYTHON" scripts/train_stage3_revision4_seed.py \
  --qwen-model ../models/Qwen2.5-3B-Instruct \
  --concept-vocabulary configs/concepts/agri_vqa_unified_v1.json \
  --query-config configs/stage2/full_fused_text_query.json \
  --stage2-trainable-checkpoint outputs/stage2_formal_v1/formal_stage2b_revision3/runs/seed_20260804/isolated/checkpoint_trainable.pt \
  --stage2-checkpoint-sha256 3e2b7beb876e5f2b1d158226ff33741056c9b75a0f985ad029f730914cd69e50 \
  --m2-parent-checkpoint outputs/stage3_revision2_formal_v1/seed_20260825/r2_m2_token_top2/checkpoint_trainable.pt \
  --m2-parent-sha256 f70685319069771d2f36a60a7a49077dbf6f5db18e419a75d3428caabaf8ed34 \
  --cache outputs/cache/stage3_r4_independent_train24000_cal6000.pt \
  --cache-sha256 "$CACHE_SHA256" \
  --manifest-lock outputs/stage3_revision4_data_v2/manifest_lock.json \
  --manifest-lock-sha256 de48ca6b1f06af036ae758e387e99e79c703c9c77390e2bb325fc87e08d964fc \
  --model-config configs/stage3_revision4/r4_safe_semantic_top2.json \
  --output-dir "$OUTPUT" \
  --epochs 2 \
  --batch-size 4 \
  --accumulation-steps 4 \
  --learning-rate 1e-4 \
  --weight-decay 0.01 \
  --warmup-ratio 0.03 \
  --generation-samples 6000 \
  --max-new-tokens 64 \
  --checkpoint-interval-steps 500 \
  --seed "$SEED"
