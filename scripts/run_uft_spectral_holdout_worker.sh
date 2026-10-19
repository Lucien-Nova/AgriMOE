#!/usr/bin/env bash
set -euo pipefail

SEED=${1:?Seed is required}
ROOT=/home/remote/lichen/code/AgriMoE
CODE="$ROOT/AgriMoE"
PY=/home/remote/anaconda3/envs/GFM/bin/python
MANIFEST="$CODE/outputs/uft_data_finalization_v1/uft_spectral_independent_holdout_sealed.json"
PROTOCOL="$ROOT/实验方案/AgriMoE_UFT最终独立Holdout评测协议_v1.json"

case "$SEED" in
  20260891) R6=20260861 ;;
  20260892) R6=20260862 ;;
  20260893) R6=20260863 ;;
  *) echo "Unregistered final evaluation Seed: $SEED" >&2; exit 2 ;;
esac

cd "$CODE"
PYTHONPATH=. "$PY" scripts/evaluate_uft_spectral_holdout.py \
  --manifest "$MANIFEST" \
  --manifest-sha256 ea872d64bd5cfe158f0fb336abc81e1eccf3a722e14cc8beb053fa717fae5cc6 \
  --protocol "$PROTOCOL" \
  --protocol-sha256 30e33c64b422d1753d1961f34b35e3737d26e2aa6a7e085b0000b68966a72f11 \
  --r6-run-dir "outputs/stage3_revision6_formal_v1/seed_${R6}" \
  --u2-checkpoint "outputs/uft_u2_formal_v1/seed_${SEED}/checkpoint_u2_epoch_00.pt" \
  --stage1-checkpoint outputs/stage1_formal_v1/seed_20260727/phase_b/checkpoint_best.pt \
  --dofa-checkpoint ../DOFA/checkpoints/hf_repo/DOFA_ViT_base_e100.pth \
  --dofa-source-root ../DOFA \
  --qwen-model ../models/Qwen2.5-3B-Instruct \
  --concept-vocabulary configs/concepts/agri_vqa_unified_v1.json \
  --query-config configs/stage2/full_fused_text_query.json \
  --r5-model-config configs/stage3_revision5/r5_explicit_spectral_anchor_top2.json \
  --seed "$SEED" --batch-size 4 --generation-samples 64 \
  --output "outputs/uft_spectral_holdout_v1/seed_${SEED}.json"
