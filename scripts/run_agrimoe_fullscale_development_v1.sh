#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PROTOCOL="${1:-${ROOT}/configs/formal_comparisons/stage3/agrimoe_fullscale_development_v1.json}"
PROTOCOL_SHA256="${2:?protocol SHA-256 is required}"
GPU_UUID="${3:-GPU-6277c062-34f6-99c8-c94b-728ea2a63b82}"
PYTHON_BIN="${PYTHON_BIN:-/home/remote/anaconda3/envs/GFM/bin/python}"
OUTPUT_DIR="${ROOT}/outputs/agrimoe_fullscale_development_20260917_v1"
LOG_DIR="${ROOT}/logs/agrimoe_fullscale_development_20260917_v1"
RAW_RESULT="${OUTPUT_DIR}/raw_result.json"
ACCEPTANCE_RESULT="${OUTPUT_DIR}/acceptance_result.json"
REPORT="${OUTPUT_DIR}/report.md"

mkdir -p "${OUTPUT_DIR}" "${LOG_DIR}"
exec 9>"${OUTPUT_DIR}/run.lock"
if ! flock -n 9; then
  echo "another AgriMoE full-scale Development runner already holds ${OUTPUT_DIR}/run.lock" >&2
  exit 1
fi

export PYTHONPATH="${ROOT}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES="${GPU_UUID}"

cd "${ROOT}"
echo "$(date -Is) START protocol_sha256=${PROTOCOL_SHA256} gpu_uuid=${GPU_UUID}" \
  >> "${LOG_DIR}/runner.log"

if [[ ! -f "${RAW_RESULT}" ]]; then
  "${PYTHON_BIN}" scripts/evaluate_agrimoe_fullscale_development_v1.py \
    --protocol "${PROTOCOL}" \
    --protocol-sha256 "${PROTOCOL_SHA256}" \
    --output "${RAW_RESULT}" \
    --device cuda:0 \
    >> "${LOG_DIR}/evaluation.log" 2>&1
fi

if [[ ! -f "${ACCEPTANCE_RESULT}" || ! -f "${REPORT}" ]]; then
  "${PYTHON_BIN}" scripts/finalize_agrimoe_fullscale_development_v1.py \
    --protocol "${PROTOCOL}" \
    --protocol-sha256 "${PROTOCOL_SHA256}" \
    --raw-result "${RAW_RESULT}" \
    --output "${ACCEPTANCE_RESULT}" \
    --report "${REPORT}" \
    >> "${LOG_DIR}/finalize.log" 2>&1
fi

echo "$(date -Is) COMPLETE acceptance=${ACCEPTANCE_RESULT} report=${REPORT}" \
  >> "${LOG_DIR}/runner.log"
