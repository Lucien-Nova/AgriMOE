#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/remote/lichen/code/AgriMoE/AgriMoE
CONFIG=configs/formal_comparisons/stage3/w35_accum32_horizon128_generation_weight_gpu2_v2.json
CONFIG_SHA=fb3d9c6f494a7c227d2275568eaf411b07dfe71f160f14d902a2e87319806277
GPU_UUID=GPU-dbb4587e-0877-e8d9-dd1c-a1745db5d1f0
LOGDIR=logs/w35_accum32_horizon128_generation_weight_gpu2_20260911_v1
OUTPUT=outputs/w35_accum32_horizon128_generation_weight_gpu2_20260911_v1

cd "$ROOT"
mkdir -p "$LOGDIR"
exec 9>"$LOGDIR/queue_v2.lock"
flock -n 9 || { echo "duplicate queue refused" >&2; exit 73; }
[[ ! -e "$OUTPUT" ]] || { echo "training output already exists" >&2; exit 74; }

while true; do
  free_mib=$(nvidia-smi -i 2 --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')
  foreign_pids=$(nvidia-smi -i 2 --query-compute-apps=pid --format=csv,noheader,nounits \
    | grep -E '^[0-9]+$' || true)
  if [[ "$free_mib" -ge 24000 && -z "$foreign_pids" ]]; then
    break
  fi
  printf '%s WAIT free_mib=%s foreign_pids=%s\n' \
    "$(date --iso-8601=seconds)" "$free_mib" "${foreign_pids//$'\n'/,}" \
    >> "$LOGDIR/queue_v2.log"
  sleep 300
done

printf '%s LAUNCH config_sha256=%s\n' "$(date --iso-8601=seconds)" "$CONFIG_SHA" \
  >> "$LOGDIR/queue_v2.log"
set +e
CUDA_VISIBLE_DEVICES="$GPU_UUID" PYTHONPATH=. \
  /home/remote/anaconda3/envs/GFM/bin/python \
  scripts/run_w35_accum32_horizon128_generation_weight_gpu2_v1.py \
  --config "$CONFIG" --sha256 "$CONFIG_SHA" --mode gpu \
  >> "$LOGDIR/gpu_v2.log" 2>&1
code=$?
set -e
printf '%s EXIT code=%s no_retry=true\n' "$(date --iso-8601=seconds)" "$code" \
  >> "$LOGDIR/queue_v2.log"
exit "$code"
