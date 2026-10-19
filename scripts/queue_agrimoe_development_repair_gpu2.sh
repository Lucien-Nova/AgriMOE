#!/usr/bin/env bash
set -euo pipefail
cd /home/remote/lichen/code/AgriMoE/AgriMoE
mkdir -p logs/agrimoe_development_repair_v1
exec >>logs/agrimoe_development_repair_v1/queue.log 2>&1
exec 9>logs/agrimoe_development_repair_v1/queue.lock
flock -n 9 || exit 1
echo "$(date -Is) queued; external formal Test has priority"
while true; do
  READY=true
  for model in qwen llava; do
    REPORT="outputs/external_track_b_formal_test_r2/${model}/seed_20260911/formal_test_summary.json"
    if [[ ! -f "$REPORT" ]] || ! jq -e '.status == "EXTERNAL_TRACK_B_RETAINED_COMPLETED"' "$REPORT" >/dev/null; then
      READY=false
    fi
  done
  APPS=$(nvidia-smi -i 2 --query-compute-apps=pid --format=csv,noheader,nounits)
  if [[ "$READY" == true ]] && ! printf '%s\n' "$APPS" | grep -qE '^[[:space:]]*[0-9]+'; then
    if ! tmux has-session -t external_track_b_test_gpu2 2>/dev/null; then break; fi
  fi
  sleep 120
done
export CUDA_VISIBLE_DEVICES=2
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=. PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "$(date -Is) starting Development-only diagnostics and fixed one-epoch continuation"
exec /home/remote/anaconda3/envs/GFM/bin/python scripts/run_agrimoe_development_repair.py \
  --config configs/formal_comparisons/stage3/agrimoe_development_repair_v1.json \
  --sha256 f6e1da052d3feae5ff7e09ac8516ce2a86f15e2a52828fbff1811cdba9efc9d4
