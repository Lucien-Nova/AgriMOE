#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/remote/lichen/code/AgriMoE/AgriMoE"
RUN_VERSION="${AGRIMOE_R5_RUN_VERSION:-v1}"
SMOKE_VERSION="${AGRIMOE_R5_SMOKE_VERSION:-$RUN_VERSION}"
if [[ ! "$RUN_VERSION" =~ ^v[0-9]+$ || ! "$SMOKE_VERSION" =~ ^v[0-9]+$ ]]; then
  echo "R5 run and smoke versions must use vN format" >&2
  exit 2
fi
LOG_ROOT="outputs/logs/stage3_revision5_formal_${RUN_VERSION}"
SMOKE="outputs/stage3_revision5_smoke_${SMOKE_VERSION}/seed_20260861_smoke/seed_summary.json"
CACHE_REPORT="outputs/stage3_revision5_data_v1/cache_report.json"

if [[ $# -eq 0 ]]; then
  GPUS=(1 4 6)
elif [[ $# -eq 3 ]]; then
  GPUS=("$1" "$2" "$3")
else
  echo "usage: $0 [GPU_SEED61 GPU_SEED62 GPU_SEED63]" >&2
  exit 2
fi

cd "$ROOT"
if [[ "$(jq -r '.passed' "$SMOKE")" != "true" ]]; then
  echo "R5 smoke gate has not passed" >&2
  exit 1
fi
if [[ "$(jq -r '.engineering_checks.auxiliary_loss_applied // false' "$SMOKE")" != "true" ]]; then
  echo "R5 smoke did not apply the auxiliary routing loss" >&2
  exit 1
fi
if [[ "$(jq -r '.passed' "$CACHE_REPORT")" != "true" ]]; then
  echo "R5 cache gate has not passed" >&2
  exit 1
fi
if [[ "${GPUS[0]}" == "${GPUS[1]}" || "${GPUS[0]}" == "${GPUS[2]}" || "${GPUS[1]}" == "${GPUS[2]}" ]]; then
  echo "formal R5 Seeds require three distinct GPUs" >&2
  exit 1
fi

mkdir -p "$LOG_ROOT"
SEEDS=(20260861 20260862 20260863)
for index in "${!SEEDS[@]}"; do
  seed="${SEEDS[$index]}"
  gpu="${GPUS[$index]}"
  session="agrimoe_r5_${RUN_VERSION}_seed_${seed}"
  output="outputs/stage3_revision5_formal_${RUN_VERSION}/seed_${seed}"
  if [[ -e "$output" ]] || tmux has-session -t "$session" 2>/dev/null; then
    echo "R5 output or tmux session already exists for Seed $seed" >&2
    exit 1
  fi
  free_mib="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$gpu")"
  if (( free_mib < 25000 )); then
    echo "GPU $gpu has only ${free_mib} MiB free; refusing R5 launch" >&2
    exit 1
  fi
done

for index in "${!SEEDS[@]}"; do
  seed="${SEEDS[$index]}"
  gpu="${GPUS[$index]}"
  session="agrimoe_r5_${RUN_VERSION}_seed_${seed}"
  log="$ROOT/$LOG_ROOT/seed_${seed}.log"
  tmux new-session -d -s "$session" \
    "cd '$ROOT' && AGRIMOE_R5_RUN_VERSION='$RUN_VERSION' bash scripts/run_stage3_revision5_seed.sh '$seed' '$gpu' 2>&1 | tee '$log'"
done

printf '%s\n' "${GPUS[*]}" > "$LOG_ROOT/gpu_assignment.lock"
echo "launched Stage3-R5 ${RUN_VERSION} Seeds ${SEEDS[*]} on GPUs ${GPUS[*]}"
