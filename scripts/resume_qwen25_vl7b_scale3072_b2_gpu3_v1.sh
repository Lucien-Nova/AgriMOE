#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/remote/lichen/code/AgriMoE/AgriMoE"
PYTHON="/home/remote/anaconda3/envs/GFM/bin/python"
GPU_ID="${GPU_ID:-3}"
PROTOCOL="${ROOT}/../实验方案/AgriMoE_Qwen2.5-VL-7B_Scale3072完整Development预注册协议_v1.json"
PROTOCOL_SHA256="f5a9a6ef3a415fc09059faf0a5affd0f9663de9973b5b0e6b7ec9087a467ddee"
B1_OUTPUT="${ROOT}/outputs/qwen25_vl7b_scale3072_development_b1_20260920_v1"
B2_OUTPUT="${ROOT}/outputs/qwen25_vl7b_scale3072_development_b2_20260920_v1"
REPORT="${ROOT}/outputs/qwen25_vl7b_scale3072_development_comparison_20260920_v1/report.json"
B1_PATTERN="scripts.evaluate_qwen25_vl7b_scale3072_development.*--arm b1_warm_moe"
B2_PATTERN="scripts.evaluate_qwen25_vl7b_scale3072_development.*--arm b2_warm_moe_gate"

cd "${ROOT}"

if [[ "$(sha256sum "${PROTOCOL}" | awk '{print $1}')" != "${PROTOCOL_SHA256}" ]]; then
  echo "Scale3072 Development protocol SHA-256 mismatch" >&2
  exit 2
fi

if [[ ! -f "${B2_OUTPUT}/result.json" ]]; then
  if pgrep -f "${B2_PATTERN}" >/dev/null; then
    echo "B2 Development evaluator is already running" >&2
    exit 3
  fi
  echo "[$(date --iso-8601=seconds)] resuming B2 Development on physical GPU${GPU_ID}"
  CUDA_VISIBLE_DEVICES="${GPU_ID}" PYTHONUNBUFFERED=1 "${PYTHON}" -u \
    -m scripts.evaluate_qwen25_vl7b_scale3072_development \
    --protocol "${PROTOCOL}" \
    --protocol-sha256 "${PROTOCOL_SHA256}" \
    --arm b2_warm_moe_gate \
    --output-dir "${B2_OUTPUT}" \
    --device cuda:0 \
    --resume
  echo "[$(date --iso-8601=seconds)] B2 Development completed"
else
  echo "[$(date --iso-8601=seconds)] B2 result already complete"
fi

while [[ ! -f "${B1_OUTPUT}/result.json" ]]; do
  if ! pgrep -f "${B1_PATTERN}" >/dev/null; then
    echo "B1 evaluator ended without result.json; refusing to finalize" >&2
    exit 4
  fi
  echo "[$(date --iso-8601=seconds)] waiting for B1 Development result"
  sleep 60
done

if [[ -f "${REPORT}" ]]; then
  echo "[$(date --iso-8601=seconds)] Scale3072 report already exists"
  exit 0
fi

"${PYTHON}" -m scripts.finalize_qwen25_vl7b_scale3072_development \
  --protocol "${PROTOCOL}" \
  --protocol-sha256 "${PROTOCOL_SHA256}" \
  --output "${REPORT}"
echo "[$(date --iso-8601=seconds)] Scale3072 Development finalized; Test remains sealed"
