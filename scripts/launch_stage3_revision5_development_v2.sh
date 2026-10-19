#!/usr/bin/env bash
set -euo pipefail

# Run each frozen Seed on one GPU; no optimizer or backward pass is constructed.
ROOT="/home/remote/lichen/code/AgriMoE/AgriMoE"
OUTPUT_ROOT="outputs/stage3_revision5_development_v2"
LOG_ROOT="outputs/logs/stage3_revision5_development_v2"

if [[ $# -eq 0 ]]; then
  GPUS=(0 1 6)
elif [[ $# -eq 3 ]]; then
  GPUS=("$1" "$2" "$3")
else
  echo "usage: $0 [GPU_SEED61 GPU_SEED62 GPU_SEED63]" >&2
  exit 2
fi

cd "$ROOT"
if [[ -e "$OUTPUT_ROOT" ]]; then
  echo "refusing repeated R5 Development evaluation: $OUTPUT_ROOT" >&2
  exit 1
fi
if [[ "${GPUS[0]}" == "${GPUS[1]}" || "${GPUS[0]}" == "${GPUS[2]}" || "${GPUS[1]}" == "${GPUS[2]}" ]]; then
  echo "R5 Development Seeds require three distinct GPUs" >&2
  exit 1
fi

SEEDS=(20260861 20260862 20260863)
R4_SHAS=(
  ccf328c9f76db350ab5f4fb47cc869b12a341cf4a30780080326c0d8b5bca85c
  a4b3d9d419620437cfbc2cf63da6b1aa0ee5cde0578627e6aeeff86e2e29e3cc
  1c1d60d7ece8e7b322b3419328acb457a9545db52ed1fa6463fa46d302a7cca7
)
R5_SHAS=(
  07d3f808aa0a48b7d58caae5e092cde659dacf45e8727016aee0139a1c4799c0
  bf878dc3f7d41967873f0f17a48526a3e22d7e118b7e3b3ebe2d22dc98b95c9b
  1151f84dfe4ed085fa3107d3566d9d6f22ae5ad533d508efd5c497d7bf1dee5d
)

for index in "${!SEEDS[@]}"; do
  seed="${SEEDS[$index]}"
  summary="outputs/stage3_revision5_formal_v2/seed_${seed}/seed_summary.json"
  if [[ "$(jq -r '.passed' "$summary")" != "true" || "$(jq -r '.engineering_checks.auxiliary_loss_applied' "$summary")" != "true" ]]; then
    echo "Seed $seed does not authorize Development" >&2
    exit 1
  fi
  free_mib="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "${GPUS[$index]}")"
  if (( free_mib < 20000 )); then
    echo "GPU ${GPUS[$index]} has only ${free_mib} MiB free" >&2
    exit 1
  fi
done

mkdir -p "$OUTPUT_ROOT" "$LOG_ROOT"
for index in "${!SEEDS[@]}"; do
  seed="${SEEDS[$index]}"
  gpu="${GPUS[$index]}"
  output="$OUTPUT_ROOT/seed_${seed}"
  log="$ROOT/$LOG_ROOT/seed_${seed}.log"
  session="agrimoe_r5_dev_v2_seed_${seed}"
  command="CUDA_VISIBLE_DEVICES='$gpu' PYTHONPATH='$ROOT' /home/remote/anaconda3/envs/GFM/bin/python scripts/evaluate_stage3_revision5_development.py \
    --seed '$seed' \
    --qwen-model ../models/Qwen2.5-3B-Instruct \
    --concept-vocabulary configs/concepts/agri_vqa_unified_v1.json \
    --query-config configs/stage2/full_fused_text_query.json \
    --stage2-trainable-checkpoint outputs/stage2_formal_v1/formal_stage2b_revision3/runs/seed_20260804/isolated/checkpoint_trainable.pt \
    --stage2-checkpoint-sha256 3e2b7beb876e5f2b1d158226ff33741056c9b75a0f985ad029f730914cd69e50 \
    --m2-parent-checkpoint outputs/stage3_revision2_formal_v1/seed_20260825/r2_m2_token_top2/checkpoint_trainable.pt \
    --m2-parent-sha256 f70685319069771d2f36a60a7a49077dbf6f5db18e419a75d3428caabaf8ed34 \
    --r4-parent-checkpoint outputs/stage3_revision4_formal_v1/seed_${seed}/checkpoint_trainable.pt \
    --r4-parent-sha256 '${R4_SHAS[$index]}' \
    --r5-checkpoint outputs/stage3_revision5_formal_v2/seed_${seed}/checkpoint_trainable.pt \
    --r5-checkpoint-sha256 '${R5_SHAS[$index]}' \
    --seed-summary outputs/stage3_revision5_formal_v2/seed_${seed}/seed_summary.json \
    --r4-cache outputs/cache/stage3_r4_independent_train24000_cal6000.pt \
    --r4-cache-sha256 de6bf86ecec0d740f054246b6990e0cf9dc386b10ee09693199ebcc766da7d46 \
    --r5-cache outputs/stage3_revision5_data_v1/paired_spectral_train_cache.pt \
    --r5-cache-sha256 0339b2480485209607e0f2867c354a0b5a487d3f27ccc32b40ed6cdf0ad68968 \
    --r5-cache-report outputs/stage3_revision5_data_v1/cache_report.json \
    --protocol ../实验方案/Stage3_Revision5光谱感知训练预注册协议.md \
    --model-config configs/stage3_revision5/r5_explicit_spectral_anchor_top2.json \
    --output-dir '$output' \
    --batch-size 4"
  tmux new-session -d -s "$session" \
    "set -o pipefail; cd '$ROOT' && $command 2>&1 | tee '$log'"
done

printf '%s\n' "${GPUS[*]}" > "$LOG_ROOT/gpu_assignment.lock"
echo "launched R5 Development Seeds ${SEEDS[*]} on GPUs ${GPUS[*]}"
