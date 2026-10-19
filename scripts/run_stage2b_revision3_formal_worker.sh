#!/usr/bin/env bash

set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo "usage: $0 <seed> <gpu-index>" >&2
  exit 2
fi

SEED="$1"
GPU_INDEX="$2"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="/home/remote/anaconda3/envs/GFM/bin/python"
LOCK="$ROOT/configs/formal_comparisons/stage2/stage2b_revision3_formal_v1.json"
OUTPUT_ROOT="$ROOT/outputs/stage2_formal_v1/formal_stage2b_revision3/runs"
LOG_ROOT="$ROOT/logs/stage2_formal_v1/formal_stage2b_revision3"

case "$SEED" in
  20260802)
    STAGE2A="$ROOT/outputs/stage2_formal_v1/formal_stage2a/runs/full/seed_20260802/full/checkpoint_trainable.pt"
    STAGE2A_SHA="0a91aca0ead0140976642be2b6726fff1cf6912c54bde7fe352c3fd24d2922d6"
    ;;
  20260803)
    STAGE2A="$ROOT/outputs/stage2_formal_v1/formal_stage2a/runs/full/seed_20260803/full/checkpoint_trainable.pt"
    STAGE2A_SHA="a742c5fb7dab8a2ef469246910477df02b614d886be9391eae070fc76d59948b"
    ;;
  20260804)
    STAGE2A="$ROOT/outputs/stage2_formal_v1/formal_stage2a/runs/full/seed_20260804/full/checkpoint_trainable.pt"
    STAGE2A_SHA="69469b0a592df4ef08091905d5a5e258bc10d7ec914ee0e64583edbde1b90c58"
    ;;
  *) echo "unregistered Revision 3 formal seed: $SEED" >&2; exit 2 ;;
esac

SEED_ROOT="$OUTPUT_ROOT/seed_$SEED"
if [[ -e "$SEED_ROOT" ]]; then
  echo "refusing to overwrite Revision 3 formal seed: $SEED_ROOT" >&2
  exit 1
fi
mkdir -p "$SEED_ROOT" "$LOG_ROOT/seed_$SEED"
cd "$ROOT"

# The formal worker refuses to allocate GPU memory if any locked input has changed.
"$PYTHON" - "$LOCK" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

lock_path = Path(sys.argv[1]).resolve()
root = lock_path.parents[3]
lock = json.loads(lock_path.read_text())
if lock.get("status") != "LOCKED_BEFORE_REVISION3_FORMAL":
    raise SystemExit("Revision 3 formal lock is not frozen")
for entry in [*lock["inputs"], *lock["frozen_code"]]:
    path = (root / entry["path"]).resolve()
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            hasher.update(chunk)
    if hasher.hexdigest() != entry["sha256"]:
        raise SystemExit(f"Revision 3 formal SHA mismatch: {path}")
PY

export CUDA_VISIBLE_DEVICES="$GPU_INDEX"
export TOKENIZERS_PARALLELISM=false

run_training() {
  local arm="$1"
  local output="$SEED_ROOT/$arm"
  local log="$LOG_ROOT/seed_$SEED/$arm.log"
  {
    date --iso-8601=seconds
    echo "stage=stage2b_revision3_formal arm=$arm seed=$SEED gpu=$GPU_INDEX"
    "$PYTHON" scripts/train_stage2b_revision3.py \
      --arm "$arm" \
      --candidate-id R3-C-FORMAL \
      --metadata-cache outputs/cache/stage2b_online_metadata_v1.pt \
      --expected-metadata-sha256 d6a79363b47cd244432efcec16591e1067ba0dace9d0be6db05fc0e5968b0852 \
      --stage2a-checkpoint "$STAGE2A" \
      --expected-stage2a-checkpoint-sha256 "$STAGE2A_SHA" \
      --stage1-checkpoint outputs/stage1_formal_v1/seed_20260727/phase_b/checkpoint_best.pt \
      --expected-stage1-checkpoint-sha256 f2ffa5f75ece3be8ada5924fd028c4c952aea1f6c71a36e0edb232fd2194625f \
      --dofa-checkpoint ../DOFA/checkpoints/hf_repo/DOFA_ViT_base_e100.pth \
      --dofa-source-root ../DOFA \
      --qwen-model ../models/Qwen2.5-3B-Instruct \
      --query-config configs/stage2/full_fused_text_query.json \
      --concept-vocabulary configs/concepts/agri_vqa_unified_v1.json \
      --output-dir "$output" \
      --adapter-bottleneck 128 \
      --adapter-learning-rate 5e-4 \
      --language-objective sample-balanced \
      --train-per-dataset 12000 \
      --development-per-dataset 1200 \
      --epochs 5 \
      --batch-size 4 \
      --workers 4 \
      --bridge-learning-rate 1e-4 \
      --lora-learning-rate 2e-5 \
      --weight-decay 0.01 \
      --max-new-tokens 48 \
      --seed "$SEED"
    date --iso-8601=seconds
  } > "$log" 2>&1
}

run_training isolated

{
  date --iso-8601=seconds
  "$PYTHON" scripts/evaluate_stage2b_revision3_retention.py \
    --stage1-checkpoint outputs/stage1_formal_v1/seed_20260727/phase_b/checkpoint_best.pt \
    --expected-stage1-sha256 f2ffa5f75ece3be8ada5924fd028c4c952aea1f6c71a36e0edb232fd2194625f \
    --stage2b-checkpoint "$SEED_ROOT/isolated/checkpoint_trainable.pt" \
    --dofa-checkpoint ../DOFA/checkpoints/hf_repo/DOFA_ViT_base_e100.pth \
    --dofa-source-root ../DOFA \
    --bigearthnet-manifest ../datasets/BigEarthNet-S2/manifests/stage1_formal_v1.json \
    --honghu-manifest ../datasets/whu_hi/manifests/honghu_spectral_transfer_development_v1.json \
    --adapter-bottleneck 128 \
    --output "$SEED_ROOT/isolated/modality_retention.json" \
    --bigearthnet-samples 256 \
    --batch-size 4 \
    --workers 2 \
    --minimum-spectral-cosine 0.99999 \
    --maximum-alignment-cosine-drop 0.05
  date --iso-8601=seconds
} > "$LOG_ROOT/seed_$SEED/modality_retention.log" 2>&1

run_training frozen
date --iso-8601=seconds > "$SEED_ROOT/formal_worker_complete.marker"
