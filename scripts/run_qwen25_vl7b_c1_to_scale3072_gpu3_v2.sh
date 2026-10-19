#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/remote/lichen/code/AgriMoE/AgriMoE"
PYTHON="/home/remote/anaconda3/envs/GFM/bin/python"
GPU_ID="${GPU_ID:-3}"
C1_PATTERN="scripts.evaluate_qwen25_vl7b_development.*qwen25_vl7b_development_c1_20260920_v1"
C1_RESULT="${ROOT}/outputs/qwen25_vl7b_development_c1_20260920_v1/result.json"
C1_REPORT="${ROOT}/outputs/qwen25_vl7b_development_c1_comparison_20260920_v1/report.json"
C1_PROTOCOL="${ROOT}/../实验方案/AgriMoE_Qwen2.5-VL-7B_C1完整Development预注册协议_v1.json"
C1_PROTOCOL_SHA256="fb491f0ee09cd3440eae7f29620039faaba2e16cb3616821a27ac8ad18f07cb1"
SCALE_PROTOCOL="${ROOT}/../实验方案/AgriMoE_Qwen2.5-VL-7B_RGB_Scale3072预注册协议_v1.json"
SCALE_OUTPUT_B1="${ROOT}/outputs/qwen25_vl7b_rgb_scale3072_c2_20260920_v1"
SCALE_OUTPUT_B2="${ROOT}/outputs/qwen25_vl7b_rgb_scale3072_gate_c2_20260920_v1"

cd "${ROOT}"

echo "[$(date --iso-8601=seconds)] waiting for C1 Development"
while [[ ! -f "${C1_RESULT}" ]]; do
  if ! pgrep -f "${C1_PATTERN}" >/dev/null; then
    echo "[$(date --iso-8601=seconds)] C1 process ended without result.json" >&2
    exit 3
  fi
  sleep 60
done

while pgrep -f "${C1_PATTERN}" >/dev/null; do
  sleep 5
done
echo "[$(date --iso-8601=seconds)] C1 Development completed"

if [[ -e "${C1_REPORT}" ]]; then
  echo "refusing to overwrite existing C1 comparison report: ${C1_REPORT}" >&2
  exit 4
fi
"${PYTHON}" -m scripts.finalize_qwen25_vl7b_development \
  --protocol "${C1_PROTOCOL}" \
  --protocol-sha256 "${C1_PROTOCOL_SHA256}" \
  --output "${C1_REPORT}"

if [[ -e "${SCALE_PROTOCOL}" ]]; then
  echo "refusing to overwrite existing scale protocol: ${SCALE_PROTOCOL}" >&2
  exit 5
fi
"${PYTHON}" -m scripts.prepare_qwen25_vl7b_rgb_scale3072_protocol
SCALE_PROTOCOL_SHA256="$(sha256sum "${SCALE_PROTOCOL}" | awk '{print $1}')"
echo "[$(date --iso-8601=seconds)] scale protocol SHA256=${SCALE_PROTOCOL_SHA256}"

run_arm() {
  local arm="$1"
  local output_dir="$2"
  if [[ -e "${output_dir}" ]]; then
    echo "refusing to overwrite existing ${arm} output: ${output_dir}" >&2
    exit 6
  fi
  echo "[$(date --iso-8601=seconds)] starting ${arm}"
  CUDA_VISIBLE_DEVICES="${GPU_ID}" PYTHONUNBUFFERED=1 "${PYTHON}" -u \
    -m scripts.train_qwen25_vl7b_rgb_scale3072 \
    --protocol "${SCALE_PROTOCOL}" \
    --protocol-sha256 "${SCALE_PROTOCOL_SHA256}" \
    --mode screen \
    --arm "${arm}" \
    --output-dir "${output_dir}" \
    --device cuda:0
  echo "[$(date --iso-8601=seconds)] completed ${arm}"
}

run_arm "b1_warm_moe" "${SCALE_OUTPUT_B1}"
run_arm "b2_warm_moe_gate" "${SCALE_OUTPUT_B2}"
echo "[$(date --iso-8601=seconds)] both scale arms completed"
