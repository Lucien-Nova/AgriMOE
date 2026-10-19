#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/remote/lichen/code/AgriMoE/AgriMoE"
PYTHON="/home/remote/anaconda3/envs/GFM/bin/python"
GPU_ID="${GPU_ID:-3}"
MIN_FREE_MIB="${MIN_FREE_MIB:-22000}"
SCALE_REPORT="${ROOT}/outputs/qwen25_vl7b_scale3072_development_comparison_20260920_v1/report.json"
PROTOCOL="${ROOT}/../实验方案/AgriMoE_Qwen2.5-VL-7B_RGB_PlantExpert80K预注册协议_v1.json"
SCALE_PATTERN="scripts.evaluate_qwen25_vl7b_scale3072_development.*--arm"

cd "${ROOT}"

echo "[$(date --iso-8601=seconds)] waiting for terminal Scale3072 Development report"
while [[ ! -f "${SCALE_REPORT}" ]]; do
  if ! pgrep -f "${SCALE_PATTERN}" >/dev/null; then
    echo "Scale3072 evaluators ended without a final report" >&2
    exit 2
  fi
  sleep 60
done

STATUS="$(${PYTHON} - "${SCALE_REPORT}" <<'PY'
import json
import sys
print(json.load(open(sys.argv[1]))["status"])
PY
)"
if [[ "${STATUS}" != "QWEN25_VL7B_SCALE3072_DEVELOPMENT_NO_DELIVERY_CANDIDATE" ]]; then
  echo "[$(date --iso-8601=seconds)] Scale3072 status=${STATUS}; RGB-80k fallback not authorized"
  exit 0
fi

if [[ ! -f "${PROTOCOL}" ]]; then
  "${PYTHON}" -m scripts.prepare_qwen25_vl7b_rgb_plantexpert80k_protocol
fi
PROTOCOL_SHA256="$(sha256sum "${PROTOCOL}" | awk '{print $1}')"
readarray -t FIELDS < <("${PYTHON}" - "${PROTOCOL}" <<'PY'
import json
import sys
from pathlib import Path

protocol = json.load(open(sys.argv[1]))
arm = protocol["execution"]["screen"]["arms"]
if len(arm) != 1:
    raise SystemExit("RGB-80k protocol must select exactly one arm")
arm = arm[0]
root = Path("/home/remote/lichen/code/AgriMoE")
print(arm)
print((root / protocol["execution"]["smoke"]["outputs"][arm]).resolve())
print((root / protocol["execution"]["screen"]["outputs"][arm]).resolve())
PY
)
ARM="${FIELDS[0]}"
SMOKE_OUTPUT="${FIELDS[1]}"
TRAIN_OUTPUT="${FIELDS[2]}"

wait_for_memory() {
  local free_mib
  while true; do
    free_mib="$(nvidia-smi --id="${GPU_ID}" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')"
    if [[ "${free_mib}" -ge "${MIN_FREE_MIB}" ]]; then
      return
    fi
    echo "[$(date --iso-8601=seconds)] GPU${GPU_ID} free=${free_mib} MiB; waiting for ${MIN_FREE_MIB} MiB"
    sleep 60
  done
}

validate_result() {
  local result_path="$1"
  local expected_exposures="$2"
  local expected_updates="$3"
  "${PYTHON}" - "${result_path}" "${expected_exposures}" "${expected_updates}" <<'PY'
import json
import sys

result = json.load(open(sys.argv[1]))
training = result["training"]
invariants = result["invariants"]
required_true = (
    "dense_parent_loaded",
    "expert_clones_exact_at_initialization",
    "frozen_parameters_unchanged",
    "required_gradients_present",
)
if (
    int(training["train_exposures"]) != int(sys.argv[2])
    or int(training["optimizer_updates"]) != int(sys.argv[3])
    or not all(invariants[name] is True for name in required_true)
    or int(invariants["native_dense_ffn_replacements"]) != 0
    or int(invariants["development_forwards"]) != 0
    or int(invariants["test_forwards"]) != 0
):
    raise SystemExit("RGB-80k Train-only result audit failed")
PY
}

if [[ ! -f "${SMOKE_OUTPUT}/result.json" ]]; then
  wait_for_memory
  echo "[$(date --iso-8601=seconds)] starting RGB-80k real-Train smoke on GPU${GPU_ID} arm=${ARM}"
  CUDA_VISIBLE_DEVICES="${GPU_ID}" PYTHONUNBUFFERED=1 "${PYTHON}" -u \
    -m scripts.train_qwen25_vl7b_rgb_plantexpert80k \
    --protocol "${PROTOCOL}" \
    --protocol-sha256 "${PROTOCOL_SHA256}" \
    --mode smoke \
    --arm "${ARM}" \
    --output-dir "${SMOKE_OUTPUT}" \
    --device cuda:0
fi
validate_result "${SMOKE_OUTPUT}/result.json" 8 1

if [[ -f "${TRAIN_OUTPUT}/result.json" ]]; then
  validate_result "${TRAIN_OUTPUT}/result.json" 80000 10000
  echo "[$(date --iso-8601=seconds)] RGB-80k Train-only result already complete"
  exit 0
fi

wait_for_memory
echo "[$(date --iso-8601=seconds)] starting RGB-80k Train-only on GPU${GPU_ID} arm=${ARM}"
RESUME_ARGS=()
if [[ -f "${TRAIN_OUTPUT}/progress.pt" ]]; then
  RESUME_ARGS=(--resume "${TRAIN_OUTPUT}/progress.pt")
fi
CUDA_VISIBLE_DEVICES="${GPU_ID}" PYTHONUNBUFFERED=1 "${PYTHON}" -u \
  -m scripts.train_qwen25_vl7b_rgb_plantexpert80k \
  --protocol "${PROTOCOL}" \
  --protocol-sha256 "${PROTOCOL_SHA256}" \
  --mode screen \
  --arm "${ARM}" \
  --output-dir "${TRAIN_OUTPUT}" \
  --device cuda:0 \
  "${RESUME_ARGS[@]}"
validate_result "${TRAIN_OUTPUT}/result.json" 80000 10000
echo "[$(date --iso-8601=seconds)] RGB-80k Train-only completed; preparing Development"

DEVELOPMENT_PROTOCOL="${ROOT}/../实验方案/AgriMoE_Qwen2.5-VL-7B_PlantExpert80K完整Development预注册协议_v1.json"
DEVELOPMENT_OUTPUT="${ROOT}/outputs/qwen25_vl7b_plantexpert80k_development_20260920_v1"
DEVELOPMENT_REPORT="${ROOT}/outputs/qwen25_vl7b_plantexpert80k_development_report_20260920_v1/report.json"
if [[ ! -f "${DEVELOPMENT_PROTOCOL}" ]]; then
  "${PYTHON}" -m scripts.prepare_qwen25_vl7b_plantexpert80k_development_protocol
fi
DEVELOPMENT_PROTOCOL_SHA256="$(sha256sum "${DEVELOPMENT_PROTOCOL}" | awk '{print $1}')"

if [[ ! -f "${DEVELOPMENT_OUTPUT}/result.json" ]]; then
  wait_for_memory
  DEVELOPMENT_RESUME_ARGS=()
  if [[ -f "${DEVELOPMENT_OUTPUT}/predictions.jsonl" ]]; then
    DEVELOPMENT_RESUME_ARGS=(--resume)
  fi
  echo "[$(date --iso-8601=seconds)] starting complete RGB-80k Development on GPU${GPU_ID}"
  CUDA_VISIBLE_DEVICES="${GPU_ID}" PYTHONUNBUFFERED=1 "${PYTHON}" -u \
    -m scripts.evaluate_qwen25_vl7b_plantexpert80k_development \
    --protocol "${DEVELOPMENT_PROTOCOL}" \
    --protocol-sha256 "${DEVELOPMENT_PROTOCOL_SHA256}" \
    --arm "${ARM}" \
    --output-dir "${DEVELOPMENT_OUTPUT}" \
    --device cuda:0 \
    "${DEVELOPMENT_RESUME_ARGS[@]}"
fi

if [[ ! -f "${DEVELOPMENT_REPORT}" ]]; then
  "${PYTHON}" -m scripts.finalize_qwen25_vl7b_plantexpert80k_development \
    --protocol "${DEVELOPMENT_PROTOCOL}" \
    --protocol-sha256 "${DEVELOPMENT_PROTOCOL_SHA256}" \
    --output "${DEVELOPMENT_REPORT}"
fi
echo "[$(date --iso-8601=seconds)] RGB-80k complete Development finalized; Test remains sealed"
