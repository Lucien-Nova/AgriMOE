#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/remote/lichen/code/AgriMoE/AgriMoE"
PYTHON="/home/remote/anaconda3/envs/GFM/bin/python"
CACHE="outputs/cache/stage3_r4_independent_train24000_cal6000.pt"
REPORT="outputs/cache/stage3_r4_independent_train24000_cal6000_report.json"
LOG_ROOT="outputs/logs/stage3_revision4_formal_v1"

cd "$ROOT"
mkdir -p "$LOG_ROOT"
if [[ ! -e "$CACHE" && ! -e "$REPORT" ]]; then
  # Cache once on GPU 1 so all three Seeds later share immutable mmap-backed tensors.
  CUDA_VISIBLE_DEVICES=1 PYTHONPATH="$ROOT" "$PYTHON" \
    scripts/prepare_stage3_r4_vlm_cache.py \
    --plant-root ../datasets/PlantExpertVQA \
    --train-manifest outputs/stage3_revision4_data_v2/independent_train_manifest.json \
    --train-manifest-sha256 abfeb50296c30bdb3d15b5d4b447247d4bb044a03cfdca038789f59547311cce \
    --calibration-manifest outputs/stage3_revision4_data_v2/independent_calibration_manifest.json \
    --calibration-manifest-sha256 547f52726a5e8413aedf4b7238440e0108b563855eca61d4ff35429a8538d199 \
    --stage1-checkpoint outputs/stage1_formal_v1/seed_20260727/phase_b/checkpoint_best.pt \
    --stage1-checkpoint-sha256 f2ffa5f75ece3be8ada5924fd028c4c952aea1f6c71a36e0edb232fd2194625f \
    --dofa-checkpoint ../DOFA/checkpoints/hf_repo/DOFA_ViT_base_e100.pth \
    --dofa-checkpoint-sha256 4720985e42b918ac0307009eb06121a3435d9bbce6fd95446f84824a538165b1 \
    --dofa-source-root ../DOFA \
    --qwen-model ../models/Qwen2.5-3B-Instruct \
    --train-per-task 4000 \
    --calibration-per-task 1000 \
    --output-cache "$CACHE" \
    --output-report "$REPORT" \
    2>&1 | tee "$LOG_ROOT/cache_build.log"
elif [[ ! -f "$CACHE" || ! -f "$REPORT" ]]; then
  echo "partial R4 cache artifacts found; refusing automatic repair" >&2
  exit 1
fi

CACHE_SHA256="$(jq -r '.cache_sha256' "$REPORT")"
ACTUAL_CACHE_SHA256="$(sha256sum "$CACHE" | awk '{print $1}')"
if [[ -z "$CACHE_SHA256" || "$CACHE_SHA256" != "$ACTUAL_CACHE_SHA256" ]]; then
  echo "R4 cache report does not match the cache file" >&2
  exit 1
fi

# Formal Seeds are isolated in separate tmux sessions and GPUs after one cache lock passes.
SEEDS=(20260861 20260862 20260863)
GPUS=(1 2 3)
for index in "${!SEEDS[@]}"; do
  seed="${SEEDS[$index]}"
  gpu="${GPUS[$index]}"
  session="stage3_r4_seed_${seed}"
  log="$ROOT/$LOG_ROOT/seed_${seed}.log"
  if tmux has-session -t "$session" 2>/dev/null; then
    echo "tmux session already exists: $session" >&2
    exit 1
  fi
  tmux new-session -d -s "$session" \
    "cd '$ROOT' && bash scripts/run_stage3_revision4_formal_seed.sh '$seed' '$gpu' '$CACHE_SHA256' 2>&1 | tee '$log'"
done

printf '%s\n' "$CACHE_SHA256" > "$LOG_ROOT/cache_sha256.lock"
echo "launched Stage3-R4 Seeds on GPUs 1,2,3 with cache $CACHE_SHA256"
