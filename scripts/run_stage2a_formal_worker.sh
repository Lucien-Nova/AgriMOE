#!/usr/bin/env bash

set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo "usage: $0 <query-mode> <gpu-index>" >&2
  exit 2
fi

MODE="$1"
GPU_INDEX="$2"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="/home/remote/anaconda3/envs/GFM/bin/python"
CACHE="$ROOT/outputs/cache/stage2_formal_v1_epoch88_train12000_dev1200.pt"
REPORT="$ROOT/outputs/stage2_formal_v1/formal_cache/cache_build_report.json"
LOG_ROOT="$ROOT/logs/stage2_formal_v1/formal_stage2a"
OUTPUT_ROOT="$ROOT/outputs/stage2_formal_v1/formal_stage2a/runs"

case "$MODE" in
  fixed) QUERY_CONFIG="configs/stage2/fixed_query.json" ;;
  task) QUERY_CONFIG="configs/stage2/task_query.json" ;;
  concept) QUERY_CONFIG="configs/stage2/concept_query.json" ;;
  no-task) QUERY_CONFIG="configs/stage2/no_task_fused_text_query.json" ;;
  no-concept) QUERY_CONFIG="configs/stage2/no_concept_fused_text_query.json" ;;
  full) QUERY_CONFIG="configs/stage2/full_fused_text_query.json" ;;
  *) echo "unknown query mode: $MODE" >&2; exit 2 ;;
esac

if [[ ! -f "$CACHE" || ! -f "$REPORT" ]]; then
  echo "formal Stage 2 cache/report is missing" >&2
  exit 1
fi

mkdir -p "$LOG_ROOT/$MODE" "$OUTPUT_ROOT/$MODE"
cd "$ROOT"

# Each worker owns one architecture and runs all registered seeds sequentially on one GPU.
for SEED in 20260802 20260803 20260804; do
  RUN_ROOT="$OUTPUT_ROOT/$MODE/seed_$SEED"
  LOG="$LOG_ROOT/$MODE/seed_$SEED.log"
  if [[ -e "$RUN_ROOT" || -e "$LOG" ]]; then
    echo "refusing to overwrite existing formal run: $RUN_ROOT or $LOG" >&2
    exit 1
  fi
  mkdir -p "$RUN_ROOT"
  {
    date --iso-8601=seconds
    echo "mode=$MODE seed=$SEED gpu=$GPU_INDEX"
    sha256sum "$QUERY_CONFIG" scripts/train_stage2_vlm_acceptance.py
    CUDA_VISIBLE_DEVICES="$GPU_INDEX" "$PYTHON" scripts/train_stage2_vlm_acceptance.py \
      --cddm-root ../datasets/CDDM \
      --plant-root ../datasets/PlantExpertVQA \
      --stage1-checkpoint outputs/stage1_formal_v1/seed_20260727/phase_b/checkpoint_best.pt \
      --expected-stage1-sha256 f2ffa5f75ece3be8ada5924fd028c4c952aea1f6c71a36e0edb232fd2194625f \
      --dofa-checkpoint ../DOFA/checkpoints/hf_repo/DOFA_ViT_base_e100.pth \
      --dofa-source-root ../DOFA \
      --qwen-model ../models/Qwen2.5-3B-Instruct \
      --concept-vocabulary configs/concepts/agri_vqa_unified_v1.json \
      --query-configs "$QUERY_CONFIG" \
      --output-dir "$RUN_ROOT" \
      --cache-path "$CACHE" \
      --train-per-dataset 12000 \
      --val-per-dataset 1200 \
      --epochs 5 \
      --batch-size 4 \
      --learning-rate 1e-4 \
      --lora-learning-rate 2e-5 \
      --seed "$SEED" \
      --full-development-generation \
      --evaluate-final-only
    date --iso-8601=seconds
  } > "$LOG" 2>&1
done
