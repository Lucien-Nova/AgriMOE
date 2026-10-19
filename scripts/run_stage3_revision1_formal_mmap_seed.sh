#!/usr/bin/env bash

set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo "usage: $0 <20260811|20260812|20260813> <gpu-index>" >&2
  exit 2
fi

SEED="$1"
GPU_INDEX="$2"
case "$SEED" in
  20260811|20260812|20260813) ;;
  *) echo "unregistered Stage 3 formal mmap seed: $SEED" >&2; exit 2 ;;
esac

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="/home/remote/anaconda3/envs/GFM/bin/python"
LOCK="$ROOT/configs/formal_comparisons/stage3/stage3_revision1_formal_mmap_v2.json"
OUTPUT="$ROOT/outputs/stage3_revision1_formal_mmap_v2/seed_$SEED"
LOG="$ROOT/logs/stage3_revision1_formal_mmap_seed_$SEED.log"

if [[ -e "$OUTPUT" || -e "$LOG" ]]; then
  echo "refusing to overwrite Stage 3 formal mmap seed $SEED" >&2
  exit 1
fi

cd "$ROOT"

# Verify all scientific inputs and executable files before allocating a GPU.
"$PYTHON" - "$LOCK" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

lock_path = Path(sys.argv[1]).resolve()
root = lock_path.parents[3]
lock = json.loads(lock_path.read_text())
if lock.get("status") != "LOCKED_BEFORE_STAGE3_REVISION1_FORMAL_MMAP":
    raise SystemExit("Stage 3 mmap formal lock is not frozen")
for entry in [*lock["inputs"], *lock["frozen_code"]]:
    path = (root / entry["path"]).resolve()
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    if digest.hexdigest() != entry["sha256"]:
        raise SystemExit(f"Stage 3 mmap formal SHA mismatch: {path}")
PY

export CUDA_VISIBLE_DEVICES="$GPU_INDEX"
export TOKENIZERS_PARALLELISM=false
# Bound per-Seed host threading so three GPU workers do not oversubscribe the CPU.
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
mkdir -p "$ROOT/outputs/stage3_revision1_formal_mmap_v2" "$ROOT/logs"

date --iso-8601=seconds | tee "$LOG"
echo "stage=stage3_revision1_formal_mmap seed=$SEED gpu=$GPU_INDEX" | tee -a "$LOG"
"$PYTHON" scripts/train_stage3_revision1_formal_mmap.py \
  --cddm-root ../datasets/CDDM \
  --plant-root ../datasets/PlantExpertVQA \
  --stage1-checkpoint outputs/stage1_formal_v1/seed_20260727/phase_b/checkpoint_best.pt \
  --dofa-checkpoint ../DOFA/checkpoints/hf_repo/DOFA_ViT_base_e100.pth \
  --dofa-source-root ../DOFA \
  --qwen-model ../models/Qwen2.5-3B-Instruct \
  --concept-vocabulary configs/concepts/agri_vqa_unified_v1.json \
  --query-config configs/stage2/full_fused_text_query.json \
  --stage2-trainable-checkpoint outputs/stage2_formal_v1/formal_stage2b_revision3/runs/seed_20260804/isolated/checkpoint_trainable.pt \
  --expected-stage2-checkpoint-sha256 3e2b7beb876e5f2b1d158226ff33741056c9b75a0f985ad029f730914cd69e50 \
  --model-configs \
    configs/formal_comparisons/stage3/m0_dense_qwen.json \
    configs/formal_comparisons/stage3/m1_switch_style_top1.json \
    configs/formal_comparisons/stage3/m2_gshard_style_top2.json \
    configs/formal_comparisons/stage3/m3_task_concept_top2.json \
    configs/formal_comparisons/stage3/m4_agrimoe_semantic_top2.json \
  --output-dir "$OUTPUT" \
  --cache-path outputs/cache/stage2_formal_v1_epoch88_train12000_dev1200.pt \
  --expected-cache-sha256 6c0748ba7d45f93ed8c2ceaf2762db961fe6e6ab39438a2b852347fbbc0847de \
  --train-per-dataset 12000 \
  --val-per-dataset 1200 \
  --epochs 5 \
  --batch-size 4 \
  --learning-rate 1e-4 \
  --language-learning-rate 2e-5 \
  --moe-learning-rate 1e-4 \
  --max-new-tokens 48 \
  --seed "$SEED" \
  2>&1 | tee -a "$LOG"
date --iso-8601=seconds | tee -a "$LOG"
