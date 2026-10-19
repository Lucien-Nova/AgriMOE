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

declare -A HASHES=(
  [as]=693fbb138fa941f8ec6a340fb84d8d2be3d9f494f29c32125777aaf9aed43376
  [co]=09ddc050648ac29f9422a98195af97c522f49de8a5535adf29b9365c336e7c39
  [gsr]=cdfb5e8fa404d0a00ef612be3fbbff435cdedf3d1324f778e6105edf441bcab9
  [oc]=5d275b5be3fd82b6dfcbe86f8b3e2d5f4c83f874a4234deb57991494d7fd6e08
  [pdd]=a850178c78ba30dc38670cd52146980d37a3edee6f3b8798cf46f47858aeb016
  [pl]=dd43d72df04cbbca4aff032fa76fae07f08031bd5734cca7786d033c423e8665
  [vpr]=e2d23244ac07fcf1e424294d8c55ec65d5690878463e1eec6fcf0b434786f0e4
)

cd "$CODE"
mkdir -p outputs/uft_agromind_single_image_v1
for subset in as co gsr oc pdd pl vpr; do
  output="outputs/uft_agromind_single_image_v1/${subset}_seed_${SEED}.json"
  [[ -f "$output" ]] && continue
  PYTHONPATH=. "$PY" scripts/evaluate_uft_retained_rgb.py \
    --manifest "outputs/formal_suite_v1/retained/agromind_${subset}_retained.json" \
    --manifest-sha256 "${HASHES[$subset]}" \
    --protocol "$ROOT/实验方案/AgriMoE_UFT_AgroMind单图ZeroShot评测协议_v1.json" \
    --protocol-sha256 ac8d33fb8f05306179136e6b5a5889e83902927cabc958ed7d2ba54fd186e6c0 \
    --r6-run-dir "outputs/stage3_revision6_formal_v1/seed_${R6}" \
    --u2-checkpoint "outputs/uft_u2_formal_v1/seed_${SEED}/checkpoint_u2_epoch_00.pt" \
    --stage1-checkpoint outputs/stage1_formal_v1/seed_20260727/phase_b/checkpoint_best.pt \
    --dofa-checkpoint ../DOFA/checkpoints/hf_repo/DOFA_ViT_base_e100.pth \
    --dofa-source-root ../DOFA --qwen-model ../models/Qwen2.5-3B-Instruct \
    --concept-vocabulary configs/concepts/agri_vqa_unified_v1.json \
    --query-config configs/stage2/full_fused_text_query.json \
    --r5-model-config configs/stage3_revision5/r5_explicit_spectral_anchor_top2.json \
    --seed "$SEED" --batch-size 4 --output "$output"
done
