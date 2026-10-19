#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo "usage: $0 SEED GPU_INDEX" >&2
  exit 2
fi
SEED="$1"
GPU_INDEX="$2"
ROOT="/home/remote/lichen/code/AgriMoE/AgriMoE"
OUTPUT="outputs/stage3_revision6_formal_v1/seed_${SEED}"

case "$SEED" in
  20260861)
    R4_SHA="ccf328c9f76db350ab5f4fb47cc869b12a341cf4a30780080326c0d8b5bca85c"
    R5_SHA="07d3f808aa0a48b7d58caae5e092cde659dacf45e8727016aee0139a1c4799c0"
    ;;
  20260862)
    R4_SHA="a4b3d9d419620437cfbc2cf63da6b1aa0ee5cde0578627e6aeeff86e2e29e3cc"
    R5_SHA="bf878dc3f7d41967873f0f17a48526a3e22d7e118b7e3b3ebe2d22dc98b95c9b"
    ;;
  20260863)
    R4_SHA="1c1d60d7ece8e7b322b3419328acb457a9545db52ed1fa6463fa46d302a7cca7"
    R5_SHA="1151f84dfe4ed085fa3107d3566d9d6f22ae5ad533d508efd5c497d7bf1dee5d"
    ;;
  *) echo "unregistered R6 Seed: $SEED" >&2; exit 2 ;;
esac

cd "$ROOT"
if [[ -e "$OUTPUT" ]]; then
  echo "refusing to overwrite R6 output: $OUTPUT" >&2
  exit 1
fi
export CUDA_VISIBLE_DEVICES="$GPU_INDEX"
export PYTHONPATH="$ROOT"
exec /home/remote/anaconda3/envs/GFM/bin/python scripts/train_stage3_revision6_seed.py \
  --qwen-model ../models/Qwen2.5-3B-Instruct \
  --concept-vocabulary configs/concepts/agri_vqa_unified_v1.json \
  --query-config configs/stage2/full_fused_text_query.json \
  --stage2-trainable-checkpoint outputs/stage2_formal_v1/formal_stage2b_revision3/runs/seed_20260804/isolated/checkpoint_trainable.pt \
  --stage2-checkpoint-sha256 3e2b7beb876e5f2b1d158226ff33741056c9b75a0f985ad029f730914cd69e50 \
  --m2-parent-checkpoint outputs/stage3_revision2_formal_v1/seed_20260825/r2_m2_token_top2/checkpoint_trainable.pt \
  --m2-parent-sha256 f70685319069771d2f36a60a7a49077dbf6f5db18e419a75d3428caabaf8ed34 \
  --r4-parent-checkpoint "outputs/stage3_revision4_formal_v1/seed_${SEED}/checkpoint_trainable.pt" \
  --r4-parent-sha256 "$R4_SHA" \
  --r5-parent-checkpoint "outputs/stage3_revision5_formal_v2/seed_${SEED}/checkpoint_trainable.pt" \
  --r5-parent-sha256 "$R5_SHA" \
  --r5-parent-summary "outputs/stage3_revision5_formal_v2/seed_${SEED}/seed_summary.json" \
  --r4-cache outputs/cache/stage3_r4_independent_train24000_cal6000.pt \
  --r4-cache-sha256 de6bf86ecec0d740f054246b6990e0cf9dc386b10ee09693199ebcc766da7d46 \
  --r5-cache outputs/stage3_revision5_data_v1/paired_spectral_train_cache.pt \
  --r5-cache-sha256 0339b2480485209607e0f2867c354a0b5a487d3f27ccc32b40ed6cdf0ad68968 \
  --r5-cache-report outputs/stage3_revision5_data_v1/cache_report.json \
  --r5-model-config configs/stage3_revision5/r5_explicit_spectral_anchor_top2.json \
  --r6-config configs/stage3_revision6/r6_causal_expert_binding.json \
  --protocol ../实验方案/Stage3_Revision6专家功能绑定预注册协议.md \
  --output-dir "$OUTPUT" \
  --seed "$SEED"
