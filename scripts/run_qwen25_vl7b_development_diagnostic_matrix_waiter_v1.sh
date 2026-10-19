#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/remote/lichen/code/AgriMoE/AgriMoE"
PYTHON="/home/remote/anaconda3/envs/GFM/bin/python"
C1_REPORT="${ROOT}/outputs/qwen25_vl7b_development_c1_comparison_20260920_v1/report.json"
NATIVE_DENSE_REPORT="${ROOT}/outputs/qwen25_vl7b_native_dense_development_comparison_20260920_v1/report.json"
SCALE_REPORT="${ROOT}/outputs/qwen25_vl7b_scale3072_development_comparison_20260920_v1/report.json"
OUTPUT="${ROOT}/outputs/qwen25_vl7b_development_diagnostic_matrix_20260920_v1/report.json"

cd "${ROOT}"
echo "[$(date --iso-8601=seconds)] waiting for complete Development reports"
while [[ ! -f "${C1_REPORT}" || ! -f "${NATIVE_DENSE_REPORT}" || ! -f "${SCALE_REPORT}" ]]; do
  if [[ ! -f "${NATIVE_DENSE_REPORT}" ]] \
    && ! tmux has-session -t qwen25_native_dense_development_gpu2_20260920 2>/dev/null; then
    echo "[$(date --iso-8601=seconds)] native/dense session ended without report" >&2
    exit 2
  fi
  if [[ ! -f "${SCALE_REPORT}" ]] \
    && ! tmux has-session -t qwen25_c1_to_scale3072_v3_20260920 2>/dev/null; then
    echo "[$(date --iso-8601=seconds)] C1/Scale3072 chain ended without report" >&2
    exit 3
  fi
  sleep 60
done

if [[ -e "${OUTPUT}" ]]; then
  echo "refusing to overwrite diagnostic matrix: ${OUTPUT}" >&2
  exit 4
fi
"${PYTHON}" -m scripts.summarize_qwen25_vl7b_development_diagnostics \
  --base outputs/qwen25_vl7b_development_comparison_20260920_v1/report.json \
  --c1 "${C1_REPORT}" \
  --native-dense "${NATIVE_DENSE_REPORT}" \
  --scale "${SCALE_REPORT}" \
  --output "${OUTPUT}"
echo "[$(date --iso-8601=seconds)] complete Development diagnostic matrix finalized"
