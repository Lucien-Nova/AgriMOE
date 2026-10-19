#!/usr/bin/env bash
set -euo pipefail

# Load all frozen components and execute one official training iteration.
ROOT=/home/remote/lichen/code/AgriMoE
GPU_ID=${1:-3}
PYTHON=/home/remote/anaconda3/envs/rsgpt_repro/bin/python
REPO="$ROOT/models/baselines/manual_uploads/stage2_vlm/rsgpt/RSGPT-main/RSGPT-main"
CONFIG="$ROOT/AgriMoE/configs/formal_comparisons/stage2/rsgpt_reproduction_smoke.yaml"
BERT="$ROOT/models/baselines/runtime_dependencies/google-bert--bert-base-uncased"
TORCH_CACHE="$ROOT/models/baselines/runtime_dependencies/torch_cache"
EVA="$ROOT/models/baselines/runtime_dependencies/lavis/eva_vit_g.pth"

test -x "$PYTHON"
test -f "$BERT/pytorch_model.bin"
test -f "$EVA"
test -f "$ROOT/models/baselines/runtime_dependencies/lmsys--vicuna-13b-v1.5/config.json"
mkdir -p "$TORCH_CACHE/hub/checkpoints"
ln -sfn "$EVA" "$TORCH_CACHE/hub/checkpoints/eva_vit_g.pth"
rm -rf "$ROOT/AgriMoE/outputs/formal_comparisons_v1/reproduction_smoke/rsgpt"

cd "$REPO"
CUDA_VISIBLE_DEVICES="$GPU_ID" \
RSGPT_BERT_MODEL="$BERT" \
TORCH_HOME="$TORCH_CACHE" \
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
"$PYTHON" -m torch.distributed.run --nproc_per_node=1 train.py --cfg-path "$CONFIG"

checkpoint=$(find "$ROOT/AgriMoE/outputs/formal_comparisons_v1/reproduction_smoke/rsgpt" \
  -type f \( -name 'checkpoint*.pth' -o -name '*.pt' \) -print -quit)
test -n "$checkpoint"
touch "$ROOT/AgriMoE/outputs/formal_comparisons_v1/reproduction_smoke/rsgpt/SMOKE_COMPLETE"
echo "RSGPT_REPRODUCTION_SMOKE=PASS checkpoint=$checkpoint"
