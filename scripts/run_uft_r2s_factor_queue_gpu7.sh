#!/usr/bin/env bash
set -euo pipefail

cd /home/remote/lichen/code/AgriMoE/AgriMoE

export CUDA_VISIBLE_DEVICES=7
export PYTHONPATH=.
export TOKENIZERS_PARALLELISM=false

protocol="../实验方案/AgriMoE_UFT-R2-S_C0-C3因子筛选预注册协议.json"
protocol_sha256="f00358da9cc746c55a091430b58b08219362dadb09a220d41ce7a0dd6154d919"
cache="outputs/uft_r2s_factor_v1/shared_cache.pt"
cache_sha256="493fea8dce48484fcae162a4af7cc810741f5d6b319b51026760a97bf3621b4b"
output_root="outputs/uft_r2s_factor_v1/candidates"
log_root="logs/uft_r2s_factor_v1"

mkdir -p "${output_root}" "${log_root}"

for candidate in C0 C1 C2 C3; do
  candidate_lower="${candidate,,}"
  output_dir="${output_root}/${candidate_lower}"
  log_path="${log_root}/${candidate_lower}_gpu7.log"
  if [[ -e "${output_dir}" || -e "${log_path}" ]]; then
    echo "refusing to overwrite R2-S candidate ${candidate}" >&2
    exit 1
  fi
  echo "[$(date --iso-8601=seconds)] starting ${candidate}"
  /home/remote/anaconda3/envs/GFM/bin/python \
    scripts/train_evaluate_uft_r2s_factor.py \
    --candidate "${candidate}" \
    --cache "${cache}" \
    --cache-sha256 "${cache_sha256}" \
    --protocol "${protocol}" \
    --protocol-sha256 "${protocol_sha256}" \
    --r6-run-dir outputs/stage3_revision6_formal_v1/seed_20260861 \
    --u2-checkpoint outputs/uft_u2_formal_v1/seed_20260891/checkpoint_u2_epoch_00.pt \
    --qwen-model ../models/Qwen2.5-3B-Instruct \
    --concept-vocabulary configs/concepts/agri_vqa_unified_v1.json \
    --query-config configs/stage2/full_fused_text_query.json \
    --r5-model-config configs/stage3_revision5/r5_explicit_spectral_anchor_top2.json \
    --output-dir "${output_dir}" \
    --seed 20260891 \
    --batch-size 4 \
    --accumulation-steps 4 \
    --checkpoint-interval 25 \
    2>&1 | tee "${log_path}"
  echo "[$(date --iso-8601=seconds)] completed ${candidate}"
done

echo "[$(date --iso-8601=seconds)] R2-S C0-C3 queue completed"
