#!/usr/bin/env bash
set -euo pipefail

# Run the frozen V3 candidates serially so every candidate receives the same GPU.
CODE=/home/remote/lichen/code/AgriMoE/AgriMoE
PYTHON=/home/remote/anaconda3/envs/GFM/bin/python
PROTOCOL="$CODE/../实验方案/AgriMoE_UFT-R2-S_V3实体生成耦合因子筛选预注册协议.json"
PROTOCOL_SHA=bccd8ed576a3d4b741df7f020d0677b533486c0131829318c87c25b25aed4dc7
ROOT="$CODE/outputs/uft_r2s_entity_coupling_factor_v2"

cd "$CODE"
mkdir -p "$ROOT"
echo "protocol_sha256=$PROTOCOL_SHA"
echo "start_time=$(date --iso-8601=seconds)"

for candidate in \
  e0_continued_control \
  e1_visual_concept \
  e2_language_residual \
  e3_combined
do
  echo "candidate_start=$candidate time=$(date --iso-8601=seconds)"
  CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. "$PYTHON" -u \
    scripts/train_uft_r2s_entity_coupling_candidate.py \
    --protocol "$PROTOCOL" \
    --protocol-sha256 "$PROTOCOL_SHA" \
    --cache outputs/uft_r2s_factor_v1/shared_cache.pt \
    --cache-sha256 493fea8dce48484fcae162a4af7cc810741f5d6b319b51026760a97bf3621b4b \
    --r6-run-dir outputs/stage3_revision6_formal_v1/seed_20260861 \
    --u2-checkpoint outputs/uft_u2_formal_v1/seed_20260891/checkpoint_u2_epoch_00.pt \
    --v2-checkpoint outputs/uft_r2s_strong_baseline_tuning_v2/seed_20260891/checkpoint_epoch_03.pt \
    --qwen-model ../models/Qwen2.5-3B-Instruct \
    --concept-vocabulary configs/concepts/agri_vqa_unified_v1.json \
    --query-config configs/stage2/full_fused_text_query.json \
    --r5-model-config configs/stage3_revision5/r5_explicit_spectral_anchor_top2.json \
    --output-dir "$ROOT/$candidate" \
    --candidate "$candidate" \
    --seed 20260891 \
    --batch-size 8 \
    --accumulation-steps 2 \
    --checkpoint-interval 25
  echo "candidate_complete=$candidate time=$(date --iso-8601=seconds)"
done

PYTHONPATH=. "$PYTHON" -u scripts/select_uft_r2s_entity_coupling_candidate.py \
  --protocol "$PROTOCOL" \
  --protocol-sha256 "$PROTOCOL_SHA" \
  --candidate-root "$ROOT" \
  --output "$ROOT/factor_selection.json"

echo "queue_complete time=$(date --iso-8601=seconds)"
