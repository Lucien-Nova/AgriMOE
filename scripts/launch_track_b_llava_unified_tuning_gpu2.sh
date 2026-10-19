#!/usr/bin/env bash
set -euo pipefail

cd /home/remote/lichen/code/AgriMoE/AgriMoE

PYTHON=/home/remote/anaconda3/envs/GFM/bin/python
CONFIG=configs/formal_comparisons/stage2/track_b_llava_unified_tuning_v1.json
CONFIG_SHA=a9dbbf6c34828e0c59f8910e2148846326da7c875315b25c0a941dbf7bef2cd8
RUN_ROOT=outputs/formal_comparisons_v1/track_b/llava_unified_tuning_seed20260891_v1
CALIBRATION_ROOT=outputs/formal_comparisons_v1/track_b/llava_unified_tuning_seed20260891_calibration_v1
LOG_ROOT=logs/formal_comparisons_v1

mkdir -p "$LOG_ROOT"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONPATH=.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Resume only from the immutable checkpoint registered in trainer_state.json.
TRAIN_ARGS=(
  --config "$CONFIG"
  --config-sha256 "$CONFIG_SHA"
  --mode train
  --output-dir "$RUN_ROOT"
)
if [[ -f "$RUN_ROOT/trainer_state.json" ]]; then
  COMPLETED_UPDATES="$($PYTHON -c 'import json,sys; print(json.load(open(sys.argv[1]))["optimizer_updates"])' "$RUN_ROOT/trainer_state.json")"
  if [[ "$COMPLETED_UPDATES" -lt 752 ]]; then
    RESUME_ADAPTER="$($PYTHON -c 'import json,sys; print(json.load(open(sys.argv[1]))["last_checkpoint"])' "$RUN_ROOT/trainer_state.json")"
    TRAIN_ARGS+=(--adapter "$RESUME_ADAPTER")
  fi
else
  COMPLETED_UPDATES=0
fi

if [[ "$COMPLETED_UPDATES" -lt 752 ]]; then
  CUDA_VISIBLE_DEVICES=2 "$PYTHON" scripts/run_track_b_llava_unified.py \
    "${TRAIN_ARGS[@]}" \
    2>&1 | tee -a "$LOG_ROOT/track_b_llava_unified_tuning_seed20260891_v1.log"
fi

# Calibration is source-ordered and resumable at the prediction-row boundary.
mkdir -p "$CALIBRATION_ROOT"
for EPOCH in 01 02 03 04; do
  CHECKPOINT="$RUN_ROOT/checkpoint_epoch_${EPOCH}"
  OUTPUT="$CALIBRATION_ROOT/epoch_${EPOCH}"
  if [[ ! -f "$OUTPUT/calibration_report.json" ]]; then
    CUDA_VISIBLE_DEVICES=2 "$PYTHON" scripts/run_track_b_llava_unified.py \
      --config "$CONFIG" \
      --config-sha256 "$CONFIG_SHA" \
      --mode calibration \
      --adapter "$CHECKPOINT" \
      --output-dir "$OUTPUT" \
      2>&1 | tee -a "$CALIBRATION_ROOT/epoch_${EPOCH}.log"
  fi
done

# Select one fixed epoch using Calibration only; no Test or Holdout path is referenced.
"$PYTHON" - <<'PY'
import hashlib
import json
from pathlib import Path

calibration_root = Path(
    "outputs/formal_comparisons_v1/track_b/"
    "llava_unified_tuning_seed20260891_calibration_v1"
)
run_root = Path(
    "outputs/formal_comparisons_v1/track_b/llava_unified_tuning_seed20260891_v1"
)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


rows = []
for epoch in range(1, 5):
    report_path = calibration_root / f"epoch_{epoch:02d}/calibration_report.json"
    report = json.loads(report_path.read_text())
    per_task = report["metrics"]["per_task"]
    dataset_metrics = {}
    for dataset in ("CDDM", "PlantExpertVQA"):
        selected = [
            values for key, values in per_task.items() if key.startswith(f"{dataset}::")
        ]
        if len(selected) != 6:
            raise ValueError(f"unexpected {dataset} Calibration task count: {len(selected)}")
        dataset_metrics[dataset] = {
            "macro_task_token_f1": sum(row["token_f1"] for row in selected) / 6,
            "macro_task_rouge_l": sum(row["rouge_l"] for row in selected) / 6,
        }
    checkpoint = run_root / f"checkpoint_epoch_{epoch:02d}/adapter_model.safetensors"
    rows.append(
        {
            "epoch": epoch,
            "dataset_metrics": dataset_metrics,
            "selection_token_f1": sum(
                values["macro_task_token_f1"] for values in dataset_metrics.values()
            )
            / 2,
            "tie_break_rouge_l": sum(
                values["macro_task_rouge_l"] for values in dataset_metrics.values()
            )
            / 2,
            "checkpoint_adapter_sha256": file_sha256(checkpoint),
            "calibration_report_sha256": file_sha256(report_path),
        }
    )

winner = max(
    rows,
    key=lambda row: (
        row["selection_token_f1"],
        row["tie_break_rouge_l"],
        -row["epoch"],
    ),
)
selection = {
    "schema_version": 1,
    "scope": "LLaVA unified Track B single-seed Calibration epoch selection",
    "seed": 20260891,
    "selection_split": "CDDM Development + PlantExpertVQA Development",
    "selection_rule": "mean dataset macro-task Token-F1; then mean ROUGE-L; then earlier epoch",
    "results": rows,
    "winner": winner,
    "sealed_test_forward_count": 0,
    "formal_three_seed_authorized": False,
}
(calibration_root / "checkpoint_selection.json").write_text(
    json.dumps(selection, indent=2) + "\n"
)
print(json.dumps(selection, indent=2))
PY
