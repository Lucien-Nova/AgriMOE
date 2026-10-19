#!/usr/bin/env bash
set -euo pipefail

# Wait for immutable PlantExpertVQA reports and then aggregate all frozen UFT-v1 diagnostics.
ROOT=/home/remote/lichen/code/AgriMoE
CODE="$ROOT/AgriMoE"
PY=/home/remote/anaconda3/envs/GFM/bin/python
POLL_SECONDS=${POLL_SECONDS:-300}
SEEDS=(20260891 20260892 20260893)
PLANT_DIR="$CODE/outputs/uft_plantexpert_final_v1"
EARTH_DIR="$CODE/outputs/uft_earthvqa_zeroshot_v1"
AGMMU_DIR="$CODE/outputs/uft_agmmu_zeroshot_v1"
OUTPUT_DIR="$CODE/outputs/uft_postformal_v1"

session_exists() {
  tmux has-session -t "uft_plant_$1" 2>/dev/null
}

validate_seed_report() {
  local path=$1
  local seed=$2
  local expected_count=$3
  "$PY" - "$path" "$seed" "$expected_count" <<'PY'
import json
import math
import sys
from pathlib import Path

path, expected_seed, expected_count = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
report = json.loads(path.read_text())
if report.get("seed") != expected_seed:
    raise SystemExit(f"seed mismatch: {path}")
if report.get("sample_count") != expected_count:
    raise SystemExit(f"sample count mismatch: {path}")
if len(report.get("predictions", [])) != expected_count:
    raise SystemExit(f"prediction count mismatch: {path}")
if report.get("test_forward_count") != expected_count * 2:
    raise SystemExit(f"forward count mismatch: {path}")
for name, value in report.get("metrics", {}).items():
    if not math.isfinite(float(value)):
        raise SystemExit(f"non-finite {name}: {path}")
PY
}

wait_for_plant() {
  while true; do
    local missing=0
    for seed in "${SEEDS[@]}"; do
      local report="$PLANT_DIR/seed_${seed}.json"
      if [[ ! -s "$report" ]]; then
        missing=1
        if ! session_exists "$seed"; then
          echo "[error] Plant Seed $seed has no report and its tmux session stopped" >&2
          return 1
        fi
      fi
    done
    if [[ $missing -eq 0 ]]; then
      return 0
    fi
    echo "[wait] PlantExpertVQA reports are incomplete; sleeping ${POLL_SECONDS}s"
    sleep "$POLL_SECONDS"
  done
}

aggregate_retained() {
  local input_dir=$1
  local output=$2
  if [[ -e "$output" ]]; then
    echo "[skip] immutable aggregate exists: $output"
    return
  fi
  PYTHONPATH="$CODE" "$PY" "$CODE/scripts/aggregate_uft_retained_rgb.py" \
    --input-dir "$input_dir" --output "$output"
}

cd "$CODE"
mkdir -p "$OUTPUT_DIR"
wait_for_plant

# Validate complete raw reports before creating any aggregate artifact.
for seed in "${SEEDS[@]}"; do
  validate_seed_report "$PLANT_DIR/seed_${seed}.json" "$seed" 108865
  validate_seed_report "$EARTH_DIR/seed_${seed}.json" "$seed" 55893
  validate_seed_report "$AGMMU_DIR/seed_${seed}.json" "$seed" 768
done

aggregate_retained "$PLANT_DIR" "$PLANT_DIR/aggregate_report.json"
aggregate_retained "$EARTH_DIR" "$EARTH_DIR/aggregate_report.json"
aggregate_retained "$AGMMU_DIR" "$AGMMU_DIR/aggregate_report.json"

SUMMARY="$OUTPUT_DIR/diagnostic_summary.json"
if [[ ! -e "$SUMMARY" ]]; then
  PYTHONPATH="$CODE" "$PY" scripts/summarize_uft_postformal_diagnostics.py \
    --cddm outputs/uft_cddm_final_v1/aggregate_report.json \
    --plant outputs/uft_plantexpert_final_v1/aggregate_report.json \
    --earthvqa outputs/uft_earthvqa_zeroshot_v1/aggregate_report.json \
    --agmmu outputs/uft_agmmu_zeroshot_v1/aggregate_report.json \
    --agromind outputs/uft_agromind_single_image_v1/aggregate_report.json \
    --spectral outputs/uft_spectral_holdout_v1/aggregate_report.json \
    --output "$SUMMARY"
fi

# The marker authorizes protocol review only; it deliberately cannot launch training.
"$PY" - "$SUMMARY" "$OUTPUT_DIR/READY_FOR_UFT_R2_PROTOCOL_REVIEW.json" <<'PY'
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

summary, marker = Path(sys.argv[1]), Path(sys.argv[2])
if marker.exists():
    raise SystemExit(f"refusing to overwrite marker: {marker}")
payload = {
    "format_version": 1,
    "status": "READY_FOR_UFT_R2_PROTOCOL_REVIEW",
    "created_at_utc": datetime.now(timezone.utc).isoformat(),
    "diagnostic_summary": str(summary),
    "diagnostic_summary_sha256": hashlib.sha256(summary.read_bytes()).hexdigest(),
    "automatic_training_authorized": False,
    "reason": "Frozen Test results require protocol review; candidate selection must use Train/Calibration only.",
}
marker.write_text(json.dumps(payload, indent=2) + "\n")
PY

echo "[done] UFT-v1 frozen diagnostics are ready for UFT-R2 protocol review"
