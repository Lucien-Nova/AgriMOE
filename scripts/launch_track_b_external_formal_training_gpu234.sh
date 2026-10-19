#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/remote/lichen/code/AgriMoE/AgriMoE
PYTHON=/home/remote/anaconda3/envs/GFM/bin/python
LOCK=configs/formal_comparisons/stage2/track_b_external_formal_training_lock_v1.json
LOCK_SHA=521bc3e224f2150ccc1b47647cb1bcd8adb2880e336387ee2cddcf96be420de3
FORMAL_CLI=scripts/run_track_b_external_formal_train.py
RUN_ONE="$ROOT/scripts/run_track_b_external_formal_seed.sh"
CLAIM="$ROOT/outputs/formal_comparisons_v1/track_b/external_formal_claims/llava_seed20260912.lock"
LLAVA12_SUMMARY="$ROOT/outputs/formal_comparisons_v1/track_b/llava_unified_formal_seed20260912_v1/formal_training_summary.json"

cd "$ROOT"

"$PYTHON" "$FORMAL_CLI" \
  --lock "$LOCK" \
  --lock-sha256 "$LOCK_SHA" \
  --mode validate-lock

for gpu in 2 3 4; do
  if ! nvidia-smi -i "$gpu" --query-gpu=index --format=csv,noheader,nounits \
    >/dev/null 2>&1; then
    echo "authorized GPU $gpu is unavailable" >&2
    exit 1
  fi
done

for session in \
  trackb_external_formal_qwen_gpu2 \
  trackb_external_formal_llava_gpu4 \
  trackb_external_formal_llava12_gpu3_wait; do
  if tmux has-session -t "$session" 2>/dev/null; then
    echo "refusing to replace active session: $session" >&2
    exit 1
  fi
done

for gpu in 2 4; do
  active=$(nvidia-smi -i "$gpu" --query-compute-apps=pid \
    --format=csv,noheader,nounits 2>/dev/null | grep -E '^[[:space:]]*[0-9]+' || true)
  if [[ -n "$active" ]]; then
    echo "GPU $gpu is occupied by compute PID(s): $active" >&2
    exit 1
  fi
done

mkdir -p "$(dirname "$CLAIM")"

# GPU 2 handles all short Qwen runs first, then becomes the fallback lane for
# LLaVA seed 20260912 if GPU 3 has not claimed that seed by then.
tmux new-session -d -s trackb_external_formal_qwen_gpu2 \
  "cd '$ROOT' && \
   bash '$RUN_ONE' qwen2_5_vl_3b_instruct 20260911 2 && \
   bash '$RUN_ONE' qwen2_5_vl_3b_instruct 20260912 2 && \
   bash '$RUN_ONE' qwen2_5_vl_3b_instruct 20260913 2 && \
   bash '$RUN_ONE' llava_v1_5_7b 20260912 2 '$CLAIM'"

# GPU 4 owns two deterministic LLaVA seeds.
tmux new-session -d -s trackb_external_formal_llava_gpu4 \
  "cd '$ROOT' && \
   bash '$RUN_ONE' llava_v1_5_7b 20260911 4 && \
   bash '$RUN_ONE' llava_v1_5_7b 20260913 4"

# GPU 3 is currently shared with an unrelated process. Wait without preemption,
# then atomically claim the remaining LLaVA seed. The shared flock prevents a
# duplicate run if GPU 2 reaches the fallback job first.
tmux new-session -d -s trackb_external_formal_llava12_gpu3_wait \
  "cd '$ROOT'; \
   while nvidia-smi -i 3 --query-compute-apps=pid --format=csv,noheader,nounits \
     2>/dev/null | grep -qE '^[[:space:]]*[0-9]+'; do \
       if [[ -f '$LLAVA12_SUMMARY' ]]; then exit 0; fi; \
       sleep 60; \
   done; \
   bash '$RUN_ONE' llava_v1_5_7b 20260912 3 '$CLAIM'"

echo "launched trackb_external_formal_qwen_gpu2"
echo "launched trackb_external_formal_llava_gpu4"
echo "launched trackb_external_formal_llava12_gpu3_wait (non-preemptive waiter)"
