#!/usr/bin/env bash
set -euo pipefail

# Watch the three adaptation lanes and consume each released GPU immediately.
ROOT=/home/remote/lichen/code/AgriMoE/AgriMoE
declare -A MODELS=(
  [external_native_agrichat_gpu1]=agrichat
  [external_native_skyeye_gpu6]=skyeyegpt
  [external_native_rsgpt_gpu3]=rsgpt
)
declare -A GPUS=(
  [external_native_agrichat_gpu1]=1
  [external_native_skyeye_gpu6]=6
  [external_native_rsgpt_gpu3]=3
)

for session in external_native_agrichat_gpu1 external_native_skyeye_gpu6 external_native_rsgpt_gpu3; do
  if tmux has-session -t "$session" 2>/dev/null; then
    echo "refusing to replace active watcher: $session" >&2
    exit 1
  fi
done
for session in external_native_agrichat_gpu1 external_native_skyeye_gpu6 external_native_rsgpt_gpu3; do
  # Native best-weight jobs are independent of adaptation training and can use
  # any audited idle GPU without changing their registered model identity.
  tmux new-session -d -s "$session" \
    "cd '$ROOT' && exec env AGRIMOE_NATIVE_GPU_OVERRIDE='${GPUS[$session]}' AGRIMOE_NATIVE_SKIP_UPSTREAM=1 bash scripts/run_external_native_after_adaptation.sh '${MODELS[$session]}'"
  echo "launched $session"
done
