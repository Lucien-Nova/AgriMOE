#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/remote/lichen/code/AgriMoE/AgriMoE"
PYTHON="/home/remote/anaconda3/envs/GFM/bin/python"
PROTOCOL="../实验方案/AgriMoE_UFT-R2-S_W17类别均衡监督对比筛选预注册协议.json"
PROTOCOL_SHA256="74706a51625259171cc2986c104366680b7f9f0d38b85af4378d01e6acd31fbf"

cd "${ROOT}"

# Wait for every existing compute process to leave physical GPU 0.
while [[ -n "$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | tr -d '[:space:]')" ]]; do
  printf '%s GPU0_BUSY_WAITING\n' "$(date --iso-8601=seconds)"
  sleep 30
done

printf '%s GPU0_IDLE_STARTING_SMOKE\n' "$(date --iso-8601=seconds)"
PYTHONPATH=. CUDA_VISIBLE_DEVICES=0 "${PYTHON}" \
  scripts/train_select_uft_r2s_balanced_supcon_w17.py \
  --protocol "${PROTOCOL}" \
  --protocol-sha256 "${PROTOCOL_SHA256}" \
  --local-cache outputs/uft_r2s_local_entity_w3_v1/local_feature_cache.pt \
  --expansion-cache outputs/uft_r2s_plant_expansion_w6_v1/feature_cache.pt \
  --concept-vocabulary configs/concepts/agri_vqa_unified_v1.json \
  --output-dir outputs/uft_r2s_balanced_supcon_w17_smoke_v1 \
  --seed 20260891 \
  --smoke

printf '%s W17_SMOKE_PASSED_STARTING_FORMAL\n' "$(date --iso-8601=seconds)"
PYTHONPATH=. CUDA_VISIBLE_DEVICES=0 "${PYTHON}" \
  scripts/train_select_uft_r2s_balanced_supcon_w17.py \
  --protocol "${PROTOCOL}" \
  --protocol-sha256 "${PROTOCOL_SHA256}" \
  --local-cache outputs/uft_r2s_local_entity_w3_v1/local_feature_cache.pt \
  --expansion-cache outputs/uft_r2s_plant_expansion_w6_v1/feature_cache.pt \
  --concept-vocabulary configs/concepts/agri_vqa_unified_v1.json \
  --output-dir outputs/uft_r2s_balanced_supcon_w17_v1 \
  --seed 20260891

printf '%s W17_FORMAL_COMPLETED\n' "$(date --iso-8601=seconds)"
