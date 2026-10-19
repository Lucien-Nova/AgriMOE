#!/usr/bin/env bash
set -euo pipefail

SEED=${1:?Seed is required}
ROOT=/home/remote/lichen/code/AgriMoE
CODE="$ROOT/AgriMoE"
PY=/home/remote/anaconda3/envs/GFM/bin/python
case "$SEED" in
  20260891) R6=20260861 ;;
  20260892) R6=20260862 ;;
  20260893) R6=20260863 ;;
  *) exit 2 ;;
esac
cd "$CODE"
PYTHONPATH=. "$PY" scripts/evaluate_uft_retained_rgb.py \
  --manifest outputs/formal_suite_v1/retained/plantexpertvqa_test_retained.json \
  --manifest-sha256 7047953cbfb59d39e7d9d83682ef6cd2a1ce030f70efa8877e808f5675b81154 \
  --protocol "$ROOT/实验方案/AgriMoE_UFT农业InDomain最终评测协议_v1.json" \
  --protocol-sha256 c63409e4e068bda5c45e64a5be95eaff0f35e6e2030ee7cd7e335b4343417747 \
  --r6-run-dir "outputs/stage3_revision6_formal_v1/seed_${R6}" \
  --u2-checkpoint "outputs/uft_u2_formal_v1/seed_${SEED}/checkpoint_u2_epoch_00.pt" \
  --stage1-checkpoint outputs/stage1_formal_v1/seed_20260727/phase_b/checkpoint_best.pt \
  --dofa-checkpoint ../DOFA/checkpoints/hf_repo/DOFA_ViT_base_e100.pth \
  --dofa-source-root ../DOFA --qwen-model ../models/Qwen2.5-3B-Instruct \
  --concept-vocabulary configs/concepts/agri_vqa_unified_v1.json \
  --query-config configs/stage2/full_fused_text_query.json \
  --r5-model-config configs/stage3_revision5/r5_explicit_spectral_anchor_top2.json \
  --seed "$SEED" --batch-size 4 \
  --output "outputs/uft_plantexpert_final_v1/seed_${SEED}.json"
