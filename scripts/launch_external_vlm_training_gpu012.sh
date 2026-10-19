#!/usr/bin/env bash
set -euo pipefail

# Launch one resumable external-model queue per GPU. Each recipe performs
# preflight, engineering Smoke, full Train, Calibration, and checkpoint selection.
ROOT=/home/remote/lichen/code/AgriMoE/AgriMoE
RECIPE="$ROOT/scripts/run_external_vlm_recipe.sh"

declare -A SESSION_COMMANDS=(
  [external_u1_qwen_gpu4]="bash '$RECIPE' configs/formal_comparisons/stage2/external_upper_qwen_u1_v1.json cbae4a338c0b9aab88ac94e424f7fb62e9f8bcc4f6c170f6fa4a6f969c205685 4 && bash '$RECIPE' configs/formal_comparisons/stage2/external_upper_rs_llava_u0_v1.json 2b76296e5016c494d1b9323868e2c4a128870ac6af8938136e95cd5e6d0b978f 4 && bash '$RECIPE' configs/formal_comparisons/stage2/external_upper_agrillava_u0_v1.json 5c2c427a940f7618402782ac71b3c946b4312ec10bbe850480ab7e76bdae9feb 4"
  [external_u1_llava_gpu1]="bash '$RECIPE' configs/formal_comparisons/stage2/external_upper_llava_u1_v1.json b7af5debbad1fea1d5e00698fc94ef4555aecba9bbb2c79bf8f0454cbcedc53a 1"
  [external_u0_geo_gpu2]="bash '$RECIPE' configs/formal_comparisons/stage2/external_upper_geochat_u0_v1.json 92894de238a5f52fb56aca532f91fc8bb0666c8638e37b8d6ad9766041d4cdc4 2"
  [external_u0_skysense_gpu0]="bash '$RECIPE' configs/formal_comparisons/stage2/external_upper_skysense_u0_v1.json 38637b81e93b019263e3cd7e8316b6803062e1963d32dfb6e2eb9fd5697498c1 0"
)

cd "$ROOT"
for session in external_u1_qwen_gpu4 external_u1_llava_gpu1 external_u0_geo_gpu2 external_u0_skysense_gpu0; do
  if tmux has-session -t "$session" 2>/dev/null; then
    echo "refusing to replace active session: $session" >&2
    exit 1
  fi
done

for session in external_u1_qwen_gpu4 external_u1_llava_gpu1 external_u0_geo_gpu2 external_u0_skysense_gpu0; do
  # Do not prefix the queue with `exec`: replacing the shell at the first recipe
  # would discard every subsequent `&&`-chained model in the same GPU lane.
  tmux new-session -d -s "$session" \
    "cd '$ROOT' && ${SESSION_COMMANDS[$session]}"
  echo "launched $session"
done
