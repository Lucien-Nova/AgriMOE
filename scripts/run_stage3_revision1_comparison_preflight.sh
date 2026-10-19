#!/usr/bin/env bash

set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "usage: $0 <gpu-index>" >&2
  exit 2
fi

GPU_INDEX="$1"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="/home/remote/anaconda3/envs/GFM/bin/python"
OUTPUT="$ROOT/outputs/stage3_revision1_comparison_preflight_v1"
LOG="$ROOT/outputs/stage3_revision1_comparison_preflight_v1.log"
AGGREGATE="$OUTPUT/comparison_preflight_gate_v1.json"

if [[ -e "$OUTPUT" || -e "$LOG" ]]; then
  echo "refusing to overwrite Stage 3 comparison preflight" >&2
  exit 1
fi

cd "$ROOT"
export CUDA_VISIBLE_DEVICES="$GPU_INDEX"
export TOKENIZERS_PARALLELISM=false

date --iso-8601=seconds | tee "$LOG"
"$PYTHON" scripts/train_stage3_moe_acceptance.py \
  --cddm-root ../datasets/CDDM \
  --plant-root ../datasets/PlantExpertVQA \
  --stage1-checkpoint outputs/stage1_formal_v1/seed_20260727/phase_b/checkpoint_best.pt \
  --dofa-checkpoint ../DOFA/checkpoints/hf_repo/DOFA_ViT_base_e100.pth \
  --dofa-source-root ../DOFA \
  --qwen-model ../models/Qwen2.5-3B-Instruct \
  --concept-vocabulary configs/concepts/agri_vqa_unified_v1.json \
  --query-config configs/stage2/full_fused_text_query.json \
  --stage2-trainable-checkpoint outputs/stage2_formal_v1/formal_stage2b_revision3/runs/seed_20260804/isolated/checkpoint_trainable.pt \
  --stage2-checkpoint-format revision3 \
  --expected-stage2-checkpoint-sha256 3e2b7beb876e5f2b1d158226ff33741056c9b75a0f985ad029f730914cd69e50 \
  --rgb-adapter-bottleneck 128 \
  --language-objective sample-balanced \
  --moe-configs \
    configs/formal_comparisons/stage3/m0_dense_qwen.json \
    configs/formal_comparisons/stage3/m1_switch_style_top1.json \
    configs/formal_comparisons/stage3/m2_gshard_style_top2.json \
    configs/formal_comparisons/stage3/m3_task_concept_top2.json \
    configs/formal_comparisons/stage3/m4_agrimoe_semantic_top2.json \
  --output-dir "$OUTPUT" \
  --cache-path outputs/cache/stage2_formal_v1_epoch88_train12000_dev1200.pt \
  --expected-cache-sha256 6c0748ba7d45f93ed8c2ceaf2762db961fe6e6ab39438a2b852347fbbc0847de \
  --train-per-dataset 12000 \
  --val-per-dataset 1200 \
  --run-train-per-dataset 48 \
  --run-val-per-dataset 24 \
  --epochs 1 \
  --batch-size 4 \
  --learning-rate 1e-4 \
  --language-learning-rate 2e-5 \
  --moe-learning-rate 1e-4 \
  --generation-samples 48 \
  --max-new-tokens 16 \
  --full-development-generation \
  --seed 20260804 \
  2>&1 | tee -a "$LOG"

"$PYTHON" scripts/aggregate_stage3_revision1_comparisons.py \
  --run-roots "$OUTPUT" \
  --protocol preflight \
  --expected-epochs 1 \
  --expected-generation-count 48 \
  --output "$AGGREGATE" \
  2>&1 | tee -a "$LOG"
date --iso-8601=seconds | tee -a "$LOG"
