#!/usr/bin/env bash
set -euo pipefail

# Compare the frozen Q0-R0 path and W20 gate using Train-only loss interventions.
cd /home/remote/lichen/code/AgriMoE/AgriMoE
export CUDA_VISIBLE_DEVICES=1
export PYTHONPATH=.
export TOKENIZERS_PARALLELISM=false

PYTHON=/home/remote/anaconda3/envs/GFM/bin/python
GATE_SHA=d40a6f9c26861fd6249098e5b873869098a05fceb7bcec77681761a3be48f602

COMMON_ARGS=(
  --cache outputs/uft_r2s_factor_v1/shared_cache.pt
  --cache-sha256 493fea8dce48484fcae162a4af7cc810741f5d6b319b51026760a97bf3621b4b
  --r6-run-dir outputs/stage3_revision6_formal_v1/seed_20260861
  --u2-checkpoint outputs/uft_u2_formal_v1/seed_20260891/checkpoint_u2_epoch_00.pt
  --qwen-model ../models/Qwen2.5-3B-Instruct
  --concept-vocabulary configs/concepts/agri_vqa_unified_v1.json
  --query-config configs/stage2/full_fused_text_query.json
  --r5-model-config configs/stage3_revision5/r5_explicit_spectral_anchor_top2.json
  --gate-checkpoint outputs/uft_r2s_w20_posterior_gate_v4/gate.pt
  --gate-checkpoint-sha256 "$GATE_SHA"
  --seed 20260891
  --per-task 100
  --batch-size 4
  --loss-only
)

"$PYTHON" -u scripts/evaluate_uft_r2s_w20_train_visual_audit.py \
  "${COMMON_ARGS[@]}" \
  --output outputs/uft_r2s_w20_train_visual_loss_v4.json \
  2>&1 | tee logs/uft_r2s_w20_train_visual_loss_v4.log

"$PYTHON" -u scripts/evaluate_uft_r2s_w20_train_visual_audit.py \
  "${COMMON_ARGS[@]}" \
  --disable-gate \
  --output outputs/uft_r2s_w20_train_visual_loss_q0r0.json \
  2>&1 | tee logs/uft_r2s_w20_train_visual_loss_q0r0.log
