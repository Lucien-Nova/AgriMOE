#!/usr/bin/env bash

set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo "usage: $0 <20260821|20260822|20260823> <gpu-index>" >&2
  exit 2
fi

SEED="$1"
GPU_INDEX="$2"
case "$SEED" in
  20260821|20260822|20260823) ;;
  *) echo "unregistered Revision 2 candidate seed: $SEED" >&2; exit 2 ;;
esac

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="/home/remote/anaconda3/envs/GFM/bin/python"
LOCK="$ROOT/configs/formal_comparisons/stage3/stage3_revision2_candidates_v1.json"
OUTPUT="$ROOT/outputs/stage3_revision2_candidates_v1/seed_$SEED"
LOG="$ROOT/logs/stage3_revision2_candidate_seed_$SEED.log"

if [[ -e "$OUTPUT" || -e "$LOG" ]]; then
  echo "refusing to overwrite Revision 2 candidate seed $SEED" >&2
  exit 1
fi

cd "$ROOT"
"$PYTHON" - "$LOCK" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

lock_path = Path(sys.argv[1]).resolve()
root = lock_path.parents[3]
lock = json.loads(lock_path.read_text())
if lock.get("status") != "LOCKED_BEFORE_STAGE3_REVISION2_CANDIDATES":
    raise SystemExit("Revision 2 candidate lock is not frozen")
for entry in [*lock["inputs"], *lock["frozen_code"]]:
    path = (root / entry["path"]).resolve()
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    if digest.hexdigest() != entry["sha256"]:
        raise SystemExit(f"Revision 2 candidate SHA mismatch: {path}")
PY

export CUDA_VISIBLE_DEVICES="$GPU_INDEX"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
mkdir -p "$ROOT/outputs/stage3_revision2_candidates_v1" "$ROOT/logs"

date --iso-8601=seconds | tee "$LOG"
echo "stage=stage3_revision2_candidates seed=$SEED gpu=$GPU_INDEX" | tee -a "$LOG"
"$PYTHON" scripts/train_stage3_revision2_candidates.py \
  --qwen-model ../models/Qwen2.5-3B-Instruct \
  --concept-vocabulary configs/concepts/agri_vqa_unified_v1.json \
  --query-config configs/stage2/full_fused_text_query.json \
  --stage2-trainable-checkpoint outputs/stage2_formal_v1/formal_stage2b_revision3/runs/seed_20260804/isolated/checkpoint_trainable.pt \
  --expected-stage2-checkpoint-sha256 3e2b7beb876e5f2b1d158226ff33741056c9b75a0f985ad029f730914cd69e50 \
  --cache-path outputs/cache/stage2_formal_v1_epoch88_train12000_dev1200.pt \
  --expected-cache-sha256 6c0748ba7d45f93ed8c2ceaf2762db961fe6e6ab39438a2b852347fbbc0847de \
  --model-configs \
    configs/stage3_revision2_candidates/b0_token_top2.json \
    configs/stage3_revision2_candidates/c1_semantic_025.json \
    configs/stage3_revision2_candidates/c2_semantic_050.json \
    configs/stage3_revision2_candidates/c3_semantic_100.json \
  --output-dir "$OUTPUT" \
  --train-per-dataset 6000 \
  --calibration-per-dataset 600 \
  --epochs 3 \
  --batch-size 4 \
  --learning-rate 1e-4 \
  --language-learning-rate 2e-5 \
  --moe-learning-rate 1e-4 \
  --max-new-tokens 48 \
  --seed "$SEED" \
  2>&1 | tee -a "$LOG"
date --iso-8601=seconds | tee -a "$LOG"
