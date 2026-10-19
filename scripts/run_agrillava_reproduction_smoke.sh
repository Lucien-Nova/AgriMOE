#!/usr/bin/env bash
set -euo pipefail

# Run two one-step adapter-only jobs to verify data loading and Stage 1->2 transfer.
ROOT=/home/remote/lichen/code/AgriMoE
GPU_ID=${1:-3}
PYTHON=/home/remote/anaconda3/envs/agrillava_repro/bin/python
REPO="$ROOT/third_party/baselines/stage2_vlm/agri_llava"
MANIFESTS="$ROOT/AgriMoE/outputs/formal_comparisons_v1/reproduction_data_audit/smoke_manifests"
OUTPUT="$ROOT/AgriMoE/outputs/formal_comparisons_v1/reproduction_smoke/agrillava"
VICUNA="$ROOT/models/baselines/runtime_dependencies/lmsys--vicuna-7b-v1.5"
CLIP="$ROOT/models/baselines/runtime_dependencies/openai--clip-vit-large-patch14-336"

test -x "$PYTHON"
test -f "$MANIFESTS/feature_alignment_smoke.json"
test -f "$MANIFESTS/instruction_tuning_smoke.json"
test -f "$VICUNA/config.json"
test -f "$CLIP/config.json"
if [[ -e "$OUTPUT" ]]; then
  echo "refusing to overwrite an existing Agri-LLaVA smoke attempt: $OUTPUT" >&2
  exit 3
fi
mkdir -p "$OUTPUT/stage1" "$OUTPUT/stage2"

cd "$REPO"
COMMON=(
  --model_name_or_path "$VICUNA"
  --version v1
  --vision_tower "$CLIP"
  --mm_projector_type mlp2x_gelu
  --mm_vision_select_layer -2
  --mm_use_im_start_end False
  --mm_use_im_patch_token False
  --tune_mm_mlp_adapter True
  --bf16 True
  --max_steps 1
  --per_device_train_batch_size 1
  --per_device_eval_batch_size 1
  --gradient_accumulation_steps 1
  --evaluation_strategy no
  --save_strategy no
  --learning_rate 1e-3
  --weight_decay 0
  --warmup_ratio 0
  --lr_scheduler_type constant
  --logging_steps 1
  --tf32 True
  --model_max_length 2048
  --gradient_checkpointing False
  --dataloader_num_workers 0
  --lazy_preprocess True
  --report_to none
)

CUDA_VISIBLE_DEVICES="$GPU_ID" "$PYTHON" agri_llava/train/train.py \
  "${COMMON[@]}" \
  --data_path "$MANIFESTS/feature_alignment_smoke.json" \
  --image_folder "$ROOT/datasets/Agri-LLaVA/extracted/feature_alignment" \
  --output_dir "$OUTPUT/stage1"
test -s "$OUTPUT/stage1/mm_projector.bin"

CUDA_VISIBLE_DEVICES="$GPU_ID" "$PYTHON" agri_llava/train/train.py \
  "${COMMON[@]}" \
  --data_path "$MANIFESTS/instruction_tuning_smoke.json" \
  --image_folder "$ROOT/datasets/Agri-LLaVA/extracted/instruction_tuning" \
  --pretrain_mm_mlp_adapter "$OUTPUT/stage1/mm_projector.bin" \
  --image_aspect_ratio pad \
  --output_dir "$OUTPUT/stage2"
test -s "$OUTPUT/stage2/mm_projector.bin"

"$PYTHON" - <<PY
import torch
stage1 = torch.load("$OUTPUT/stage1/mm_projector.bin", map_location="cpu")
stage2 = torch.load("$OUTPUT/stage2/mm_projector.bin", map_location="cpu")
assert stage1.keys() == stage2.keys()
assert all(torch.isfinite(value).all() for value in stage1.values())
assert all(torch.isfinite(value).all() for value in stage2.values())
changed = sum(not torch.equal(stage1[key], stage2[key]) for key in stage1)
assert changed > 0
print(f"AGRILLAVA_TWO_STAGE_SMOKE=PASS changed_tensors={changed}")
PY
touch "$OUTPUT/SMOKE_COMPLETE"
