#!/usr/bin/env bash
set -euo pipefail
if [[ $# -ne 2 ]]; then echo "usage: $0 <seed> <gpu-index>" >&2; exit 2; fi
SEED="$1" GPU="$2"
: "${DATA_ROOT:?Set DATA_ROOT containing CDDM and PlantExpertVQA}"
: "${MODEL_ROOT:?Set MODEL_ROOT containing Qwen2.5-3B-Instruct}"
: "${DOFA_ROOT:?Set DOFA_ROOT to a local DOFA checkout}"
: "${DOFA_CHECKPOINT:?Set DOFA_CHECKPOINT to local DOFA weights}"
: "${STAGE1_CHECKPOINT:?Set STAGE1_CHECKPOINT to the Stage-1 checkpoint}"
: "${OUTPUT_ROOT:=outputs/stage2a}"
CUDA_VISIBLE_DEVICES="$GPU" PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}." python scripts/train_stage2a.py \
  --cddm-root "$DATA_ROOT/CDDM" --plant-root "$DATA_ROOT/PlantExpertVQA" \
  --stage1-checkpoint "$STAGE1_CHECKPOINT" \
  --dofa-checkpoint "$DOFA_CHECKPOINT" --dofa-source-root "$DOFA_ROOT" \
  --qwen-model "$MODEL_ROOT/Qwen2.5-3B-Instruct" \
  --concept-vocabulary configs/concepts/agriculture.json \
  --query-configs configs/stage2/query_former.json \
  --output-dir "$OUTPUT_ROOT/seed_$SEED" --cache-path "$OUTPUT_ROOT/cache_$SEED.pt" \
  --train-per-dataset 12000 --val-per-dataset 1200 --epochs 5 --batch-size 4 \
  --learning-rate 1e-4 --lora-learning-rate 2e-5 --seed "$SEED" \
  --full-development-generation --evaluate-final-only
