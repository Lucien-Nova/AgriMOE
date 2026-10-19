#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/remote/lichen/code/AgriMoE/AgriMoE
SEED13_OUTPUT="$ROOT/outputs/external_track_c_agrillava_formal_test_v1/seed_20260913"
SEED13_COMPLETION="$SEED13_OUTPUT/completion.json"
LOCK=configs/formal_comparisons/stage2/external_single_run_rsgpt_gpu4_amendment_v1.json
LOCK_SHA=3e91b8ccfad07879f145bfee6770e99bb5f08db7f1f8e8a3d3ab0b9b71f06e09
PARENT_LOCK=configs/formal_comparisons/stage2/external_single_run_formal_test_v1.json
PARENT_LOCK_SHA=182522bd652a841d247cf7b7902449904e05a28b8181bec43f635bfab4055ba4
GPU_UUID=GPU-a680361b-b871-e0f3-0e03-2e317749d1b6
MINIMUM_FREE_MIB=27500
POLL_SECONDS=${POLL_SECONDS:-60}
GFM_PYTHON=/home/remote/anaconda3/envs/GFM/bin/python
RSGPT_PYTHON=/home/remote/anaconda3/envs/rsgpt_repro/bin/python
RSGPT_OUTPUT="$ROOT/outputs/external_single_run_formal_test_v1/rsgpt_reproduction_track_b_gpu4"
LOG="$ROOT/logs/external_single_run_formal_test_v1/rsgpt_reproduction_track_b_gpu4.log"
OLD_GPU2_QUEUE=external_single_formal_gpu2
GE0CHAT_CLEANUP_SESSION=external_single_geochat_finalize_gpu2

cleanup_geochat() {
  local prediction_marker="$ROOT/outputs/external_single_run_formal_test_v1/geochat_7b/predictions_complete.json"
  local completion_marker="$ROOT/outputs/external_single_run_formal_test_v1/geochat_7b/completion.json"
  local cleanup_log="$ROOT/logs/external_single_run_formal_test_v1/geochat_7b_finalize_only.log"
  while [[ ! -f "$prediction_marker" ]]; do
    echo "[$(date --iso-8601=seconds)] waiting for GeoChat predictions" >> "$cleanup_log"
    sleep "$POLL_SECONDS"
  done
  while pgrep -f 'run_external_single_run_formal_test.*--model-id geochat_7b' >/dev/null; do
    sleep 5
  done
  until "$GFM_PYTHON" -m scripts.run_external_single_run_formal_test \
    --mode finalize --lock "$PARENT_LOCK" --sha256 "$PARENT_LOCK_SHA" \
    --model-id geochat_7b >> "$cleanup_log" 2>&1; do
    echo "[$(date --iso-8601=seconds)] retrying GeoChat finalizer" >> "$cleanup_log"
    sleep 10
  done
  [[ -f "$completion_marker" ]]
  tmux kill-session -t "$OLD_GPU2_QUEUE" 2>/dev/null || true
  echo "[$(date --iso-8601=seconds)] GeoChat finalized; obsolete GPU2 RSGPT queue removed" >> "$cleanup_log"
}

if [[ "${1:-}" == "--cleanup-geochat" ]]; then
  cd "$ROOT"
  cleanup_geochat
  exit 0
fi

mkdir -p "$(dirname "$LOG")"
cd "$ROOT"

while true; do
  if [[ -f "$SEED13_COMPLETION" ]] \
    && [[ "$(jq -r '.status // empty' "$SEED13_COMPLETION")" == "COMPLETED" ]] \
    && [[ "$(jq -r '.sample_count // 0' "$SEED13_COMPLETION")" == "188743" ]]; then
    break
  fi
  echo "[$(date --iso-8601=seconds)] waiting for Agri-LLaVA seed 20260913" | tee -a "$LOG"
  sleep "$POLL_SECONDS"
done

while true; do
  free_mib=$(nvidia-smi --id="$GPU_UUID" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')
  if [[ "$free_mib" =~ ^[0-9]+$ ]] && (( free_mib >= MINIMUM_FREE_MIB )); then
    break
  fi
  echo "[$(date --iso-8601=seconds)] waiting for GPU4 memory: ${free_mib:-unknown} MiB free" | tee -a "$LOG"
  sleep "$POLL_SECONDS"
done

# The original GPU2 lane would launch the same RSGPT checkpoint after GeoChat.
# Pause only its parent shell; the active GeoChat child keeps running. A
# separate finalizer completes GeoChat and then removes the obsolete queue.
old_queue_pid=""
if tmux has-session -t "$OLD_GPU2_QUEUE" 2>/dev/null; then
  old_queue_pid=$(tmux list-panes -t "$OLD_GPU2_QUEUE" -F '#{pane_pid}' | head -n 1)
  if [[ "$old_queue_pid" =~ ^[0-9]+$ ]]; then
    kill -STOP "$old_queue_pid"
    echo "[$(date --iso-8601=seconds)] paused obsolete GPU2 queue pid=$old_queue_pid" | tee -a "$LOG"
    if ! tmux has-session -t "$GE0CHAT_CLEANUP_SESSION" 2>/dev/null; then
      tmux new-session -d -s "$GE0CHAT_CLEANUP_SESSION" -c "$ROOT" \
        "bash scripts/queue_rsgpt_after_agrillava_seed13_gpu4.sh --cleanup-geochat"
    fi
  fi
fi

echo "[$(date --iso-8601=seconds)] starting frozen RSGPT Test on GPU4 (${free_mib} MiB free)" | tee -a "$LOG"
set +e
env CUDA_VISIBLE_DEVICES="$GPU_UUID" \
  PYTHONUNBUFFERED=1 \
  HF_HUB_OFFLINE=1 \
  TRANSFORMERS_OFFLINE=1 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  RSGPT_BERT_MODEL=/home/remote/lichen/code/AgriMoE/models/baselines/runtime_dependencies/google-bert--bert-base-uncased \
  PYTHONPATH=$ROOT:/home/remote/lichen/code/AgriMoE/models/baselines/manual_uploads/stage2_vlm/rsgpt/RSGPT-main/RSGPT-main \
  "$RSGPT_PYTHON" -m scripts.run_external_single_run_formal_test \
    --mode run --lock "$LOCK" --sha256 "$LOCK_SHA" \
    --model-id rsgpt_reproduction_track_b 2>&1 | tee -a "$LOG"
run_status=${PIPESTATUS[0]}
set -e

if (( run_status != 0 )); then
  if [[ ! -s "$RSGPT_OUTPUT/predictions.jsonl" ]] && [[ -n "$old_queue_pid" ]]; then
    tmux kill-session -t "$GE0CHAT_CLEANUP_SESSION" 2>/dev/null || true
    kill -CONT "$old_queue_pid" 2>/dev/null || true
    echo "[$(date --iso-8601=seconds)] RSGPT failed before prediction; restored GPU2 fallback queue" | tee -a "$LOG"
  fi
  exit "$run_status"
fi

"$GFM_PYTHON" -m scripts.run_external_single_run_formal_test \
  --mode finalize --lock "$LOCK" --sha256 "$LOCK_SHA" \
  --model-id rsgpt_reproduction_track_b 2>&1 | tee -a "$LOG"
echo "[$(date --iso-8601=seconds)] completed frozen RSGPT Test on GPU4" | tee -a "$LOG"
