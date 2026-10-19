#!/usr/bin/env bash
set -euo pipefail
cd /home/remote/lichen/code/AgriMoE/AgriMoE
mkdir -p logs/agrimoe_development_repair_v2
exec >>logs/agrimoe_development_repair_v2/gpu1.log 2>&1
exec 9>logs/agrimoe_development_repair_v1/queue.lock
flock -n 9 || { echo "Another repair job holds the shared lock"; exit 1; }
[[ ! -e outputs/agrimoe_development_repair_v2 ]] || {
  echo "Refusing to overwrite existing continuation output"; exit 1;
}
UUID=$(nvidia-smi -i 1 --query-gpu=uuid --format=csv,noheader)
[[ "$UUID" == GPU-abd59f3c-32e3-aeca-8b87-94720edc5d25 ]] || {
  echo "GPU 1 identity changed; refusing to start"; exit 1;
}
APPS=$(nvidia-smi -i 1 --query-compute-apps=pid --format=csv,noheader,nounits)
if printf '%s\n' "$APPS" | grep -qE '^[[:space:]]*[0-9]+'; then
  echo "GPU 1 has another compute process; refusing to start"
  exit 1
fi
export CUDA_VISIBLE_DEVICES=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=. PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "$(date -Is) starting repair v2: reload gate, fixed 188 updates, Development only"
exec /home/remote/anaconda3/envs/GFM/bin/python scripts/run_agrimoe_development_continuation.py \
  --config configs/formal_comparisons/stage3/agrimoe_development_repair_v2.json \
  --sha256 2d27c5386a8e8e166c6a01106bc09d3536c6c9b7b8c5a79871445ce5d85b1713
