#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/remote/lichen/code/AgriMoE/AgriMoE"
PYTHON="/home/remote/anaconda3/envs/GFM/bin/python"
GPU="${GPU:-2}"
PROTOCOL="${ROOT}/../实验方案/AgriMoE_Qwen2.5-VL-7B_原生VLM与DenseBridge完整Development预注册协议_v1.json"
PROTOCOL_SHA256="d975038c12060d30ea6f31d1aea0107f86cd6a0a553f0733763cd0fd8ca9e3e9"
A0_OUTPUT="${ROOT}/outputs/qwen25_vl7b_native_dense_development_a0_20260920_v1"
A1_OUTPUT="${ROOT}/outputs/qwen25_vl7b_native_dense_development_a1_20260920_v1"
REPORT="${ROOT}/outputs/qwen25_vl7b_native_dense_development_comparison_20260920_v1/report.json"

cd "${ROOT}"

if [[ "$(sha256sum "${PROTOCOL}" | awk '{print $1}')" != "${PROTOCOL_SHA256}" ]]; then
  echo "native/dense Development protocol SHA-256 mismatch" >&2
  exit 2
fi

run_arm() {
  local arm="$1"
  local output="$2"
  local log="$3"
  local resume=()
  if [[ -f "${output}/result.json" ]]; then
    echo "[$(date --iso-8601=seconds)] ${arm} already complete"
    return
  fi
  if [[ -f "${output}/predictions.jsonl" ]]; then
    resume=(--resume)
  elif [[ -e "${output}" ]]; then
    echo "refusing ambiguous partial output without predictions: ${output}" >&2
    exit 3
  fi
  echo "[$(date --iso-8601=seconds)] starting ${arm} on physical GPU${GPU}"
  CUDA_VISIBLE_DEVICES="${GPU}" PYTHONUNBUFFERED=1 "${PYTHON}" -u \
    -m scripts.evaluate_qwen25_vl7b_native_dense_development \
    --protocol "${PROTOCOL}" \
    --protocol-sha256 "${PROTOCOL_SHA256}" \
    --arm "${arm}" \
    --output-dir "${output}" \
    --device cuda:0 \
    "${resume[@]}" > "${log}" 2>&1
  echo "[$(date --iso-8601=seconds)] completed ${arm}"
}

run_arm \
  "a0_native" \
  "${A0_OUTPUT}" \
  "logs/qwen25_vl7b_native_dense_development_a0_gpu2_20260920_v1.log"
run_arm \
  "a1_dense_bridge" \
  "${A1_OUTPUT}" \
  "logs/qwen25_vl7b_native_dense_development_a1_gpu2_20260920_v1.log"

if [[ -e "${REPORT}" ]]; then
  echo "refusing to overwrite native/dense Development report: ${REPORT}" >&2
  exit 4
fi
"${PYTHON}" -m scripts.finalize_qwen25_vl7b_native_dense_development \
  --protocol "${PROTOCOL}" \
  --protocol-sha256 "${PROTOCOL_SHA256}" \
  --output "${REPORT}"
echo "[$(date --iso-8601=seconds)] native/dense Development finalized; Test remains sealed"
