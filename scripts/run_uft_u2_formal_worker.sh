#!/usr/bin/env bash
set -euo pipefail

SEED=${1:?Seed is required}
ROOT=/home/remote/lichen/code/AgriMoE
CODE="$ROOT/AgriMoE"
PY=/home/remote/anaconda3/envs/GFM/bin/python
PROTOCOL="$ROOT/实验方案/AgriMoE_UFT_U2正式训练预注册协议_v1.json"
PROTOCOL_SHA=1fbf3f4fb63c8358b52ec0aabb3a465b9e5d64649f24a41266597eea0749cd25

case "$SEED" in
  20260891) R6_SEED=20260861 ;;
  20260892) R6_SEED=20260862 ;;
  20260893) R6_SEED=20260863 ;;
  *) echo "Unregistered U2 Seed: $SEED" >&2; exit 2 ;;
esac

cd "$CODE"
PYTHONPATH=. "$PY" scripts/train_uft_online_u2_seed.py \
  --project-root "$ROOT" \
  --cache outputs/uft_cached_training_v1.pt \
  --r6-run-dir "outputs/stage3_revision6_formal_v1/seed_${R6_SEED}" \
  --u1-checkpoint "outputs/uft_formal_v1/seed_${SEED}/checkpoint_u1_epoch_02.pt" \
  --stage1-checkpoint outputs/stage1_formal_v1/seed_20260727/phase_b/checkpoint_best.pt \
  --dofa-checkpoint ../DOFA/checkpoints/hf_repo/DOFA_ViT_base_e100.pth \
  --dofa-source-root ../DOFA \
  --qwen-model ../models/Qwen2.5-3B-Instruct \
  --concept-vocabulary configs/concepts/agri_vqa_unified_v1.json \
  --query-config configs/stage2/full_fused_text_query.json \
  --r5-model-config configs/stage3_revision5/r5_explicit_spectral_anchor_top2.json \
  --protocol "$PROTOCOL" --protocol-sha256 "$PROTOCOL_SHA" \
  --seed "$SEED" --output-dir "outputs/uft_u2_formal_v1/seed_${SEED}"
