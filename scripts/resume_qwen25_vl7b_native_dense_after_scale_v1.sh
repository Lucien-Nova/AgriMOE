#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/remote/lichen/code/AgriMoE/AgriMoE"
PYTHON="/home/remote/anaconda3/envs/GFM/bin/python"
SCALE_REPORT="${ROOT}/outputs/qwen25_vl7b_scale3072_development_comparison_20260920_v1/report.json"
HANDOFF="${ROOT}/outputs/qwen25_vl7b_native_dense_development_a1_20260920_v1/resource_handoff.json"
A1_PREDICTIONS="${ROOT}/outputs/qwen25_vl7b_native_dense_development_a1_20260920_v1/predictions.jsonl"

cd "${ROOT}"
"${PYTHON}" - <<'PY'
import json
from pathlib import Path

handoff = json.loads(
    Path("outputs/qwen25_vl7b_native_dense_development_a1_20260920_v1/resource_handoff.json").read_text()
)
predictions = Path(
    "outputs/qwen25_vl7b_native_dense_development_a1_20260920_v1/predictions.jsonl"
)
rows = sum(1 for line in predictions.open() if line.strip())
if (
    handoff.get("status") != "QWEN25_VL7B_A1_DEVELOPMENT_RESOURCE_HANDOFF"
    or handoff.get("resume_required") is not True
    or int(handoff.get("parameter_updates", -1)) != 0
    or int(handoff.get("test_forwards", -1)) != 0
    or rows != int(handoff.get("completed_prediction_rows", -1))
):
    raise SystemExit("A1 resource handoff audit differs")
PY

echo "[$(date --iso-8601=seconds)] waiting for Scale3072 complete Development report"
while [[ ! -f "${SCALE_REPORT}" ]]; do
  if ! tmux has-session -t qwen25_c1_to_scale3072_v3_20260920 2>/dev/null; then
    echo "[$(date --iso-8601=seconds)] Scale3072 chain ended without report" >&2
    exit 2
  fi
  sleep 60
done

"${PYTHON}" - <<'PY'
import json
from pathlib import Path

report = json.loads(
    Path("outputs/qwen25_vl7b_scale3072_development_comparison_20260920_v1/report.json").read_text()
)
policy = report.get("policy_audit", {})
if (
    int(report.get("sample_count", -1)) != 4_867
    or policy.get("partition") != "development"
    or int(policy.get("parameter_updates", -1)) != 0
    or int(policy.get("test_forwards", -1)) != 0
):
    raise SystemExit("Scale3072 report is not complete Development-only evidence")
PY

echo "[$(date --iso-8601=seconds)] Scale3072 released GPU2; resuming A1 append-only"
exec bash scripts/run_qwen25_vl7b_native_dense_development_gpu2_v1.sh
