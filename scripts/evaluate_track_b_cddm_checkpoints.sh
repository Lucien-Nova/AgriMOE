#!/usr/bin/env bash
set -euo pipefail

cd /home/remote/lichen/code/AgriMoE/AgriMoE
RUN=outputs/formal_comparisons_v1/track_b/cddm_pilot/qwen_seed20260814_v1
EVAL_ROOT=outputs/formal_comparisons_v1/track_b/cddm_pilot/qwen_seed20260814_evaluation_v1
CONFIG=configs/formal_comparisons/stage2/track_b_qwen_cddm_pilot_v1.json

# Wait for the fourth immutable epoch adapter; no Test/Holdout path is referenced here.
while [[ ! -f "$RUN/checkpoint_epoch_04/adapter_model.safetensors" ]]; do
  sleep 60
done

mkdir -p "$EVAL_ROOT"
for epoch in 01 02 03 04; do
  CUDA_VISIBLE_DEVICES=4 /home/remote/anaconda3/envs/GFM/bin/python \
    scripts/run_track_b_adaptation.py \
    --config "$CONFIG" \
    --mode evaluate \
    --adapter "$RUN/checkpoint_epoch_${epoch}" \
    --output-dir "$EVAL_ROOT/epoch_${epoch}" \
    2>&1 | tee "$EVAL_ROOT/epoch_${epoch}.log"
done

/home/remote/anaconda3/envs/GFM/bin/python - <<'PY'
import json
from pathlib import Path

root = Path("outputs/formal_comparisons_v1/track_b/cddm_pilot/qwen_seed20260814_evaluation_v1")
rows = []
for path in sorted(root.glob("epoch_*/evaluate_summary.json")):
    metrics = json.loads(path.read_text())
    rows.append({
        "epoch": int(path.parent.name.rsplit("_", 1)[1]),
        "exact_match": metrics["micro"]["exact_match"],
        "token_f1": metrics["micro"]["token_f1"],
        "rouge_l": metrics["micro"]["rouge_l"],
    })
winner = max(rows, key=lambda row: (row["token_f1"], row["rouge_l"], -row["epoch"]))
output = {"selection_split": "CDDM Development", "results": rows, "winner": winner, "sealed_test_forwards": 0}
(root / "checkpoint_selection.json").write_text(json.dumps(output, indent=2) + "\n")
print(json.dumps(output, indent=2))
PY
