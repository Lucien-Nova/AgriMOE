#!/usr/bin/env bash
set -euo pipefail

# One Seed owns one physical GPU while all Seeds share immutable mmap-backed caches.
if [[ $# -ne 2 ]]; then
  echo "usage: $0 SEED GPU_INDEX" >&2
  exit 2
fi

SEED="$1"
GPU_INDEX="$2"
ROOT="/home/remote/lichen/code/AgriMoE/AgriMoE"
PYTHON="/home/remote/anaconda3/envs/GFM/bin/python"
RUN_VERSION="${AGRIMOE_R5_RUN_VERSION:-v1}"
if [[ ! "$RUN_VERSION" =~ ^v[0-9]+$ ]]; then
  echo "invalid AGRIMOE_R5_RUN_VERSION: $RUN_VERSION" >&2
  exit 2
fi
OUTPUT="outputs/stage3_revision5_formal_${RUN_VERSION}/seed_${SEED}"

case "$SEED" in
  20260861)
    R4_SHA256="ccf328c9f76db350ab5f4fb47cc869b12a341cf4a30780080326c0d8b5bca85c"
    ;;
  20260862)
    R4_SHA256="a4b3d9d419620437cfbc2cf63da6b1aa0ee5cde0578627e6aeeff86e2e29e3cc"
    ;;
  20260863)
    R4_SHA256="1c1d60d7ece8e7b322b3419328acb457a9545db52ed1fa6463fa46d302a7cca7"
    ;;
  *)
    echo "unregistered R5 Seed: $SEED" >&2
    exit 2
    ;;
esac

cd "$ROOT"
if [[ -e "$OUTPUT" ]]; then
  echo "refusing to overwrite formal R5 output: $OUTPUT" >&2
  exit 1
fi

export CUDA_VISIBLE_DEVICES="$GPU_INDEX"
export PYTHONPATH="$ROOT"
exec "$PYTHON" scripts/train_stage3_revision5_seed.py \
  --qwen-model ../models/Qwen2.5-3B-Instruct \
  --concept-vocabulary configs/concepts/agri_vqa_unified_v1.json \
  --query-config configs/stage2/full_fused_text_query.json \
  --stage2-trainable-checkpoint outputs/stage2_formal_v1/formal_stage2b_revision3/runs/seed_20260804/isolated/checkpoint_trainable.pt \
  --stage2-checkpoint-sha256 3e2b7beb876e5f2b1d158226ff33741056c9b75a0f985ad029f730914cd69e50 \
  --m2-parent-checkpoint outputs/stage3_revision2_formal_v1/seed_20260825/r2_m2_token_top2/checkpoint_trainable.pt \
  --m2-parent-sha256 f70685319069771d2f36a60a7a49077dbf6f5db18e419a75d3428caabaf8ed34 \
  --r4-parent-checkpoint "outputs/stage3_revision4_formal_v1/seed_${SEED}/checkpoint_trainable.pt" \
  --r4-parent-sha256 "$R4_SHA256" \
  --r4-cache outputs/cache/stage3_r4_independent_train24000_cal6000.pt \
  --r4-cache-sha256 de6bf86ecec0d740f054246b6990e0cf9dc386b10ee09693199ebcc766da7d46 \
  --r5-cache outputs/stage3_revision5_data_v1/paired_spectral_train_cache.pt \
  --r5-cache-sha256 0339b2480485209607e0f2867c354a0b5a487d3f27ccc32b40ed6cdf0ad68968 \
  --r5-cache-report outputs/stage3_revision5_data_v1/cache_report.json \
  --protocol ../实验方案/Stage3_Revision5光谱感知训练预注册协议.md \
  --model-config configs/stage3_revision5/r5_explicit_spectral_anchor_top2.json \
  --output-dir "$OUTPUT" \
  --epochs 5 \
  --groups-per-dataset 144 \
  --accumulation-steps 4 \
  --learning-rate 5e-4 \
  --weight-decay 0.01 \
  --warmup-ratio 0.05 \
  --generation-samples 64 \
  --max-new-tokens 48 \
  --checkpoint-interval-steps 100 \
  --seed "$SEED"
