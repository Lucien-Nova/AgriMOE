#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/remote/lichen/code/AgriMoE
UPSTREAM=agrillava_extract_feature

# Wait for the extraction tmux session, then require its explicit completion marker.
while tmux has-session -t "$UPSTREAM" 2>/dev/null; do
  sleep 30
done

marker="$ROOT/datasets/Agri-LLaVA/extracted/feature_alignment/EXTRACTION_COMPLETE.txt"
grep -qx 'status=COMPLETE' "$marker"

ionice -c3 nice -n 19 /home/remote/anaconda3/envs/GFM/bin/python \
  "$ROOT/AgriMoE/scripts/audit_agrillava_exact_duplicates.py" \
  --feature-root "$ROOT/datasets/Agri-LLaVA/extracted/feature_alignment" \
  --instruction-root "$ROOT/datasets/Agri-LLaVA/extracted/instruction_tuning" \
  --output "$ROOT/AgriMoE/outputs/formal_comparisons_v1/reproduction_data_audit/exact_duplicate_audit.json"

echo "Agri-LLaVA exact-duplicate audit completed."
