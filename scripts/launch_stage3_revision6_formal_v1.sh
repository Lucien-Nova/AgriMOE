#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/remote/lichen/code/AgriMoE/AgriMoE"
SMOKE="outputs/stage3_revision6_smoke_v1/seed_20260861_smoke/seed_summary.json"
LOG_ROOT="outputs/logs/stage3_revision6_formal_v1"
if [[ $# -eq 0 ]]; then
  GPUS=(0 1 6)
elif [[ $# -eq 3 ]]; then
  GPUS=("$1" "$2" "$3")
else
  echo "usage: $0 [GPU_SEED61 GPU_SEED62 GPU_SEED63]" >&2
  exit 2
fi

cd "$ROOT"
if [[ "$(jq -r '.passed' "$SMOKE")" != "true" ]]; then
  echo "R6 smoke gate has not passed" >&2
  exit 1
fi
if [[ "${GPUS[0]}" == "${GPUS[1]}" || "${GPUS[0]}" == "${GPUS[2]}" || "${GPUS[1]}" == "${GPUS[2]}" ]]; then
  echo "R6 formal Seeds require distinct GPUs" >&2
  exit 1
fi
SEEDS=(20260861 20260862 20260863)
for index in "${!SEEDS[@]}"; do
  seed="${SEEDS[$index]}"
  gpu="${GPUS[$index]}"
  output="outputs/stage3_revision6_formal_v1/seed_${seed}"
  session="agrimoe_r6_v1_seed_${seed}"
  if [[ -e "$output" ]] || tmux has-session -t "$session" 2>/dev/null; then
    echo "R6 output or session already exists for Seed $seed" >&2
    exit 1
  fi
  free_mib="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$gpu")"
  if (( free_mib < 25000 )); then
    echo "GPU $gpu has only ${free_mib} MiB free" >&2
    exit 1
  fi
done

mkdir -p "$LOG_ROOT"
for index in "${!SEEDS[@]}"; do
  seed="${SEEDS[$index]}"
  gpu="${GPUS[$index]}"
  session="agrimoe_r6_v1_seed_${seed}"
  log="$ROOT/$LOG_ROOT/seed_${seed}.log"
  tmux new-session -d -s "$session" \
    "set -o pipefail; cd '$ROOT' && bash scripts/run_stage3_revision6_seed.sh '$seed' '$gpu' 2>&1 | tee '$log'"
done
printf '%s\n' "${GPUS[*]}" > "$LOG_ROOT/gpu_assignment.lock"
echo "launched Stage3-R6 Seeds ${SEEDS[*]} on GPUs ${GPUS[*]}"
