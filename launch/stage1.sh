#!/usr/bin/env bash
set -euo pipefail

: "${DATA_ROOT:?Set DATA_ROOT to the prepared Stage-1 data and manifests}"
: "${DOFA_ROOT:?Set DOFA_ROOT to a local DOFA checkout}"
: "${DOFA_CHECKPOINT:?Set DOFA_CHECKPOINT to the pretrained DOFA weights}"
: "${OUTPUT_ROOT:=outputs/stage1}"
: "${WORLD_SIZE:=3}"
: "${MASTER_PORT:=29541}"

PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}." python -m torch.distributed.run --standalone --master_port="$MASTER_PORT" \
  --nproc_per_node="$WORLD_SIZE" scripts/train_stage1.py \
  --mode unified-real --visual-backbone dofa \
  --manifest "$DATA_ROOT/manifests/stage1_train.json" \
  --hsi-manifest "$DATA_ROOT/manifests/hsi_train.json" \
  --dofa-checkpoint "$DOFA_CHECKPOINT" --dofa-source-root "$DOFA_ROOT" \
  --output-dir "$OUTPUT_ROOT/phase_a" --stage1-phase a --epochs 10 \
  --batch-size 2 --accumulation-steps 2 --workers 4 --max-samples 0 \
  --learning-rate 1e-4 --weight-decay 0.05 --scheduler cosine \
  --warmup-ratio 0.05 --min-learning-rate 1e-6 \
  --reconstruction-weight 1.0 --spectral-angle-weight 0.2 \
  --contrastive-weight 0.1 --amp-dtype bfloat16

PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}." python -m torch.distributed.run --standalone --master_port="$((MASTER_PORT + 1))" \
  --nproc_per_node="$WORLD_SIZE" scripts/train_stage1.py \
  --mode unified-real --visual-backbone dofa \
  --manifest "$DATA_ROOT/manifests/stage1_train.json" \
  --hsi-manifest "$DATA_ROOT/manifests/hsi_train.json" \
  --dofa-checkpoint "$DOFA_CHECKPOINT" --dofa-source-root "$DOFA_ROOT" \
  --initial-weights "$OUTPUT_ROOT/phase_a/checkpoint_best.pt" \
  --output-dir "$OUTPUT_ROOT/phase_b" --stage1-phase b --epochs 90 \
  --batch-size 2 --accumulation-steps 2 --workers 4 --max-samples 0 \
  --learning-rate 1e-4 --dofa-last-block-lr 1e-5 \
  --dofa-patch-embed-lr 5e-6 --weight-decay 0.05 --scheduler cosine \
  --warmup-ratio 0.05 --min-learning-rate 1e-6 --amp-dtype bfloat16
