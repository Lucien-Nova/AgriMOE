#!/usr/bin/env bash
set -euo pipefail

# Queue the three unfinished native experiments without interrupting active jobs.
ROOT=/home/remote/lichen/code/AgriMoE/AgriMoE
POLL_SECONDS=60

wait_gpu() {
  local gpu_id="$1"
  local minimum_free_mib="$2"
  while true; do
    local free_mib
    free_mib=$(nvidia-smi --id="$gpu_id" --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | tr -d ' ')
    if [[ "$free_mib" =~ ^[0-9]+$ ]] && (( free_mib >= minimum_free_mib )); then
      echo "[$(date --iso-8601=seconds)] GPU $gpu_id ready with ${free_mib}MiB free"
      return
    fi
    echo "[$(date --iso-8601=seconds)] waiting GPU $gpu_id: ${free_mib:-unknown}MiB free, need ${minimum_free_mib}MiB"
    sleep "$POLL_SECONDS"
  done
}

wait_gpu_idle() {
  local gpu_id="$1"
  local minimum_free_mib="$2"
  local maximum_utilization="$3"
  local consecutive_ready=0
  while true; do
    local free_mib utilization
    free_mib=$(nvidia-smi --id="$gpu_id" --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | tr -d ' ')
    utilization=$(nvidia-smi --id="$gpu_id" --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null | tr -d ' ')
    if [[ "$free_mib" =~ ^[0-9]+$ ]] && [[ "$utilization" =~ ^[0-9]+$ ]] \
      && (( free_mib >= minimum_free_mib )) && (( utilization <= maximum_utilization )); then
      consecutive_ready=$((consecutive_ready + 1))
      if (( consecutive_ready >= 2 )); then
        echo "[$(date --iso-8601=seconds)] GPU $gpu_id idle with ${free_mib}MiB free and ${utilization}% utilization"
        return
      fi
    else
      consecutive_ready=0
    fi
    echo "[$(date --iso-8601=seconds)] waiting idle GPU $gpu_id: ${free_mib:-unknown}MiB free, ${utilization:-unknown}% utilization"
    sleep "$POLL_SECONDS"
  done
}

run_skyeye() {
  while tmux has-session -t external_u0_skysense_gpu0 2>/dev/null; do
    echo "[$(date --iso-8601=seconds)] waiting for SkySense GPU0 lane"
    sleep "$POLL_SECONDS"
  done
  wait_gpu 0 30000
  exec bash "$ROOT/scripts/run_native_adaptation_calibration.sh" skyeyegpt 0
}

run_agrichat() {
  local state="$ROOT/outputs/formal_comparisons_v1/external_native_adaptation/agrichat_u0_seed20260891_v1/trainer_state.json"
  while [[ ! -f "$state" ]] || [[ "$(jq -r '.complete // false' "$state" 2>/dev/null)" != "true" ]]; do
    echo "[$(date --iso-8601=seconds)] waiting for AgriChat 752/752"
    sleep "$POLL_SECONDS"
  done
  while tmux has-session -t external_native_agrichat_gpu2 2>/dev/null; do
    sleep "$POLL_SECONDS"
  done
  wait_gpu 2 30000
  exec bash "$ROOT/scripts/run_native_adaptation_calibration.sh" agrichat 2
}

run_rsgpt() {
  # RSGPT occupies most of one A40, so memory alone is insufficient evidence
  # that sharing the card is safe. Require two consecutive idle observations.
  wait_gpu_idle 4 42000 5
  exec bash "$ROOT/scripts/run_rsgpt_track_b_repair_gpu.sh" 4
}

launch() {
  local session="$1"
  local function_name="$2"
  if tmux has-session -t "$session" 2>/dev/null; then
    echo "queue already active: $session"
    return
  fi
  # Re-source this launcher inside tmux so its wait helpers remain available.
  tmux new-session -d -s "$session" \
    "cd '$ROOT' && source scripts/launch_external_native_completion_queues.sh --worker '$function_name'"
  echo "launched $session"
}

if [[ "${1:-}" == "--worker" ]]; then
  case "${2:-}" in
    skyeye) run_skyeye ;;
    agrichat) run_agrichat ;;
    rsgpt) run_rsgpt ;;
    *) echo "unknown worker: ${2:-}" >&2; exit 2 ;;
  esac
  exit 0
fi

launch external_skyeye_adapt_calib_gpu0 skyeye
launch external_agrichat_adapt_calib_gpu2 agrichat
launch external_rsgpt_repair_gpu4 rsgpt
