#!/usr/bin/env bash
set -euo pipefail

cd /home/remote/lichen/code/AgriMoE/AgriMoE

export CUDA_VISIBLE_DEVICES=7
export PYTHONPATH=.
export TOKENIZERS_PARALLELISM=false

protocol="../实验方案/AgriMoE_UFT-R2-S_C2冻结确认测试预注册协议.json"
protocol_sha256="fb722117d7edc3752577f1cd6d943aede4537ec77acec778408ce298913a142e"
output="outputs/uft_r2s_c2_confirmation_v1/result.json"
log="logs/uft_r2s_c2_confirmation_v1/gpu7.log"

if [[ -e "${output}" || -e "${log}" ]]; then
  echo "refusing to overwrite frozen C2 confirmation evidence" >&2
  exit 1
fi

mkdir -p "$(dirname "${output}")" "$(dirname "${log}")"

# This command performs evaluation only; the frozen C2 checkpoint is never updated.
/home/remote/anaconda3/envs/GFM/bin/python \
  scripts/evaluate_uft_r2s_c2_confirmation.py \
  --protocol "${protocol}" \
  --protocol-sha256 "${protocol_sha256}" \
  --factor-protocol ../实验方案/AgriMoE_UFT-R2-S_C0-C3因子筛选预注册协议.json \
  --factor-protocol-sha256 f00358da9cc746c55a091430b58b08219362dadb09a220d41ce7a0dd6154d919 \
  --selection outputs/uft_r2s_factor_v1/factor_selection.json \
  --selection-sha256 5e9c559a09d4456e60d8b9749ee076ec7a53b6f32767aeec4998ba5a3f2d2cdb \
  --factor-result outputs/uft_r2s_factor_v1/candidates/c2/result.json \
  --factor-result-sha256 bcf1cb11cfdfe732b7da3fcb1b09b67b537f99fed74979b8846e624b1abace85 \
  --cache outputs/uft_r2s_factor_v1/shared_cache.pt \
  --cache-sha256 493fea8dce48484fcae162a4af7cc810741f5d6b319b51026760a97bf3621b4b \
  --checkpoint outputs/uft_r2s_factor_v1/candidates/c2/checkpoint_candidate.pt \
  --checkpoint-sha256 7765bf199c79fd3e3208a1fa688510841e0c81756bf6819cc2c594c0e4abb417 \
  --r6-run-dir outputs/stage3_revision6_formal_v1/seed_20260861 \
  --u2-checkpoint outputs/uft_u2_formal_v1/seed_20260891/checkpoint_u2_epoch_00.pt \
  --qwen-model ../models/Qwen2.5-3B-Instruct \
  --concept-vocabulary configs/concepts/agri_vqa_unified_v1.json \
  --query-config configs/stage2/full_fused_text_query.json \
  --r5-model-config configs/stage3_revision5/r5_explicit_spectral_anchor_top2.json \
  --output "${output}" \
  --seed 20260891 \
  --batch-size 4 \
  2>&1 | tee "${log}"
