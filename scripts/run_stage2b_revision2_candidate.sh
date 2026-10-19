#!/usr/bin/env bash

set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo "usage: $0 <R2-A|R2-B|R2-C> <gpu-index>" >&2
  exit 2
fi

CANDIDATE="$1"
GPU_INDEX="$2"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="/home/remote/anaconda3/envs/GFM/bin/python"
LOCK="$ROOT/configs/formal_comparisons/stage2/stage2b_revision2_candidates_v1.json"
OUTPUT_ROOT="$ROOT/outputs/stage2_formal_v1/stage2b_revision2_candidates_v1"

case "$CANDIDATE" in
  R2-A)
    DIRECTORY="r2_a"
    VISUAL_LR="2e-6"
    RETENTION_INTERVAL="16"
    ;;
  R2-B)
    DIRECTORY="r2_b"
    VISUAL_LR="2e-6"
    RETENTION_INTERVAL="8"
    ;;
  R2-C)
    DIRECTORY="r2_c"
    VISUAL_LR="1e-6"
    RETENTION_INTERVAL="8"
    ;;
  *) echo "unregistered Revision 2 candidate: $CANDIDATE" >&2; exit 2 ;;
esac

OUTPUT="$OUTPUT_ROOT/$DIRECTORY"
if [[ -e "$OUTPUT" ]]; then
  echo "refusing to overwrite Revision 2 candidate: $OUTPUT" >&2
  exit 1
fi
mkdir -p "$OUTPUT_ROOT"
cd "$ROOT"

# Candidate workers verify the frozen inputs and implementation before allocating a GPU.
"$PYTHON" - "$LOCK" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

lock_path = Path(sys.argv[1]).resolve()
root = lock_path.parents[3]
lock = json.loads(lock_path.read_text())
if lock.get("status") != "LOCKED_BEFORE_REVISION2_CANDIDATES":
    raise SystemExit("Revision 2 candidate lock is not frozen")
for entry in [*lock["inputs"], *lock["frozen_code"]]:
    path = (root / entry["path"]).resolve()
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            hasher.update(chunk)
    if hasher.hexdigest() != entry["sha256"]:
        raise SystemExit(f"Revision 2 frozen SHA mismatch: {path}")
PY

export CUDA_VISIBLE_DEVICES="$GPU_INDEX"
export TOKENIZERS_PARALLELISM=false

date --iso-8601=seconds
echo "stage=stage2b_revision2 candidate=$CANDIDATE seed=20260805 gpu=$GPU_INDEX"
"$PYTHON" scripts/train_stage2b_revision2.py \
  --arm joint \
  --candidate-id "$CANDIDATE" \
  --metadata-cache outputs/cache/stage2b_online_metadata_v1.pt \
  --expected-metadata-sha256 d6a79363b47cd244432efcec16591e1067ba0dace9d0be6db05fc0e5968b0852 \
  --stage2a-checkpoint outputs/stage2_formal_v1/formal_stage2a/runs/full/seed_20260804/full/checkpoint_trainable.pt \
  --expected-stage2a-checkpoint-sha256 69469b0a592df4ef08091905d5a5e258bc10d7ec914ee0e64583edbde1b90c58 \
  --stage1-checkpoint outputs/stage1_formal_v1/seed_20260727/phase_b/checkpoint_best.pt \
  --expected-stage1-checkpoint-sha256 f2ffa5f75ece3be8ada5924fd028c4c952aea1f6c71a36e0edb232fd2194625f \
  --dofa-checkpoint ../DOFA/checkpoints/hf_repo/DOFA_ViT_base_e100.pth \
  --dofa-source-root ../DOFA \
  --qwen-model ../models/Qwen2.5-3B-Instruct \
  --query-config configs/stage2/full_fused_text_query.json \
  --concept-vocabulary configs/concepts/agri_vqa_unified_v1.json \
  --bigearthnet-replay-manifest ../datasets/BigEarthNet-S2/manifests/stage1_formal_v1.json \
  --longkou-replay-manifest ../datasets/whu_hi/manifests/longkou_stage1_formal_train_v1.json \
  --output-dir "$OUTPUT" \
  --replay-samples-per-modality 510 \
  --replay-group-batch-size 2 \
  --retention-interval "$RETENTION_INTERVAL" \
  --retention-weight 8.0 \
  --train-per-dataset 12000 \
  --development-per-dataset 1200 \
  --epochs 3 \
  --batch-size 4 \
  --workers 4 \
  --replay-workers 2 \
  --visual-learning-rate "$VISUAL_LR" \
  --alignment-learning-rate "$VISUAL_LR" \
  --bridge-learning-rate 1e-4 \
  --lora-learning-rate 2e-5 \
  --weight-decay 0.01 \
  --max-new-tokens 48 \
  --seed 20260805

"$PYTHON" scripts/evaluate_stage2b_spectral_retention.py \
  --stage1-checkpoint outputs/stage1_formal_v1/seed_20260727/phase_b/checkpoint_best.pt \
  --expected-stage1-sha256 f2ffa5f75ece3be8ada5924fd028c4c952aea1f6c71a36e0edb232fd2194625f \
  --stage2b-checkpoint "$OUTPUT/checkpoint_trainable.pt" \
  --dofa-checkpoint ../DOFA/checkpoints/hf_repo/DOFA_ViT_base_e100.pth \
  --dofa-source-root ../DOFA \
  --bigearthnet-manifest ../datasets/BigEarthNet-S2/manifests/stage1_formal_v1.json \
  --honghu-manifest ../datasets/whu_hi/manifests/honghu_spectral_transfer_development_v1.json \
  --output "$OUTPUT/spectral_retention.json" \
  --bigearthnet-samples 256 \
  --batch-size 4 \
  --workers 2 \
  --minimum-spectral-cosine 0.985 \
  --maximum-alignment-cosine-drop 0.05

date --iso-8601=seconds > "$OUTPUT/candidate_complete.marker"
date --iso-8601=seconds

