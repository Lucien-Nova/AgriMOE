#!/usr/bin/env bash
set -euo pipefail

# Run long-context four-GPU preflights and the frozen two-stage reproduction.
ROOT=/home/remote/lichen/code/AgriMoE
CODE="$ROOT/AgriMoE"
REPO="$ROOT/third_party/baselines/stage2_vlm/agri_llava"
PYTHON=/home/remote/anaconda3/envs/agrillava_repro/bin/python
DEEPSPEED=/home/remote/anaconda3/envs/agrillava_repro/bin/deepspeed
GPU_IDS=${GPU_IDS:-1,2,3,4}
MASTER_PORT=${MASTER_PORT:-29651}
MANIFEST_ROOT="$CODE/outputs/formal_comparisons_v1/reproduction_data_audit/training_manifests"
PREFLIGHT_MANIFEST_ROOT="$CODE/outputs/formal_comparisons_v1/reproduction_data_audit/formal_preflight_manifests"
PREFLIGHT_ROOT="$CODE/outputs/formal_comparisons_v1/reproduction_preflight/agrillava_4xa40"
FORMAL_ROOT="$CODE/outputs/formal_comparisons_v1/reproduction_formal/agrillava"
AUDIT_ROOT="$CODE/outputs/formal_comparisons_v1/reproduction_formal/agrillava_audit"
LOG_ROOT="$CODE/logs/formal_comparisons_v1/reproduction_formal"
VICUNA="$ROOT/models/baselines/runtime_dependencies/lmsys--vicuna-7b-v1.5"
CLIP="$ROOT/models/baselines/runtime_dependencies/openai--clip-vit-large-patch14-336"
STAGE1_IMAGES="$ROOT/datasets/Agri-LLaVA/extracted/feature_alignment"
STAGE2_IMAGES="$ROOT/datasets/Agri-LLaVA/extracted/instruction_tuning"
STAGE1_DATA="$MANIFEST_ROOT/feature_alignment_train_decontaminated.json"
STAGE2_DATA="$MANIFEST_ROOT/instruction_tuning_train.json"
ZERO2="$REPO/scripts/zero2.json"
ZERO3="$REPO/scripts/zero3.json"
FLASH_WHEEL="$ROOT/models/baselines/runtime_dependencies/flash_attn_wheels/flash_attn-2.5.9.post1+cu122torch2.1cxx11abiFALSE-cp310-cp310-linux_x86_64.whl"

mkdir -p "$AUDIT_ROOT" "$LOG_ROOT"
test -x "$PYTHON"
test -x "$DEEPSPEED"
test -f "$VICUNA/config.json"
test -f "$CLIP/config.json"
test -f "$STAGE1_DATA"
test -f "$STAGE2_DATA"
test -f "$FLASH_WHEEL"
test -f "$PREFLIGHT_MANIFEST_ROOT/preflight_manifest_summary.json"
test -f "$CODE/outputs/formal_comparisons_v1/reproduction_smoke/agrillava/SMOKE_COMPLETE"
"$PYTHON" -c 'import flash_attn, flash_attn_2_cuda; assert flash_attn.__version__ == "2.5.9.post1"'

if [[ -f "$AUDIT_ROOT/FORMAL_TRAINING_COMPLETE" ]]; then
  echo "formal training is already complete: $FORMAL_ROOT" >&2
  exit 3
fi

IFS=',' read -ra GPU_ARRAY <<< "$GPU_IDS"
if [[ ${#GPU_ARRAY[@]} -ne 4 ]]; then
  echo "exactly four GPU IDs are required" >&2
  exit 4
fi
for gpu_id in "${GPU_ARRAY[@]}"; do
  used_mib=$(nvidia-smi --id="$gpu_id" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
  if (( used_mib > 4096 )); then
    echo "GPU $gpu_id is not idle: ${used_mib} MiB used" >&2
    exit 5
  fi
done

read -r stage1_records stage2_records <<< "$($PYTHON - "$STAGE1_DATA" "$STAGE2_DATA" <<'PY'
import json
import sys
print(len(json.load(open(sys.argv[1]))), len(json.load(open(sys.argv[2]))))
PY
)"
if [[ "$stage1_records" -ne 391081 || "$stage2_records" -ne 6160 ]]; then
  echo "unexpected formal manifest counts: $stage1_records/$stage2_records" >&2
  exit 6
fi

# This server's default NCCL P2P path stalls; the socket path passed a four-rank probe.
export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1
export NCCL_SOCKET_IFNAME=lo
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128

cat > "$AUDIT_ROOT/launch_lock.txt" <<EOF
identity=Agri-LLaVA reproduction (decontaminated)
seed=42
gpu_ids=$GPU_IDS
world_size=4
stage1_records=$stage1_records
stage1_epochs=1
stage1_micro_batch_per_gpu=16
stage1_gradient_accumulation=4
stage1_effective_global_batch=256
stage2_records=$stage2_records
stage2_epochs=3
stage2_micro_batch_per_gpu=2
stage2_gradient_accumulation=16
stage2_effective_global_batch=128
attention_implementation=flash_attention_2
flash_attention_version=2.5.9.post1
flash_attention_wheel_sha256=932debba074293888ea81ee11f111f2b9f9183da0e0bbea45a48b260d2231b41
master_port=$MASTER_PORT
started_at=$(date --iso-8601=seconds)
EOF
sha256sum "$STAGE1_DATA" "$STAGE2_DATA" "$ZERO2" "$ZERO3" "$0" \
  "$REPO/agri_llava/train/train.py" \
  "$REPO/agri_llava/train/train_mem.py" "$FLASH_WHEEL" \
  "$PREFLIGHT_MANIFEST_ROOT/preflight_manifest_summary.json" \
  > "$AUDIT_ROOT/code_manifest_and_config_sha256.txt"

COMMON=(
  --model_name_or_path "$VICUNA"
  --version v1
  --vision_tower "$CLIP"
  --mm_projector_type mlp2x_gelu
  --mm_vision_select_layer -2
  --mm_use_im_start_end False
  --mm_use_im_patch_token False
  --bf16 True
  --per_device_eval_batch_size 4
  --evaluation_strategy no
  --weight_decay 0
  --warmup_ratio 0.03
  --lr_scheduler_type cosine
  --logging_steps 1
  --tf32 True
  --model_max_length 2048
  --gradient_checkpointing True
  --dataloader_num_workers 4
  --lazy_preprocess True
  --report_to none
  --seed 42
  --data_seed 42
)

run_deepspeed() {
  local port=$1
  shift
  "$DEEPSPEED" --include "localhost:$GPU_IDS" --master_port "$port" \
    agri_llava/train/train_mem.py "$@"
}

mkdir -p "$PREFLIGHT_ROOT/stage1" "$PREFLIGHT_ROOT/stage2"
cd "$REPO"

if [[ ! -f "$AUDIT_ROOT/STAGE1_PREFLIGHT_PASS" ]]; then
  echo "[preflight] Stage 1: one FlashAttention global-batch-256 update (16x4x4)"
  run_deepspeed "$MASTER_PORT" \
    "${COMMON[@]}" \
    --deepspeed "$ZERO2" \
    --data_path "$PREFLIGHT_MANIFEST_ROOT/stage1_long_context_preflight.json" \
    --image_folder "$STAGE1_IMAGES" \
    --tune_mm_mlp_adapter True \
    --max_steps 1 \
    --per_device_train_batch_size 16 \
    --gradient_accumulation_steps 4 \
    --save_strategy no \
    --learning_rate 1e-3 \
    --output_dir "$PREFLIGHT_ROOT/stage1" \
    2>&1 | tee "$LOG_ROOT/agrillava_stage1_preflight_flash_4xa40.log"
  test -s "$PREFLIGHT_ROOT/stage1/mm_projector.bin"
  touch "$AUDIT_ROOT/STAGE1_PREFLIGHT_PASS"
else
  test -s "$PREFLIGHT_ROOT/stage1/mm_projector.bin"
  echo "[preflight] reusing the audited Stage 1 pass"
fi

echo "[preflight] Stage 2: one long-context global-batch-128 full-finetune update"
run_deepspeed "$((MASTER_PORT + 1))" \
  "${COMMON[@]}" \
  --deepspeed "$ZERO3" \
  --data_path "$PREFLIGHT_MANIFEST_ROOT/stage2_long_context_preflight.json" \
  --image_folder "$STAGE2_IMAGES" \
  --pretrain_mm_mlp_adapter "$PREFLIGHT_ROOT/stage1/mm_projector.bin" \
  --image_aspect_ratio pad \
  --group_by_modality_length True \
  --max_steps 1 \
  --per_device_train_batch_size 2 \
  --gradient_accumulation_steps 16 \
  --save_strategy no \
  --learning_rate 2e-5 \
  --output_dir "$PREFLIGHT_ROOT/stage2" \
  2>&1 | tee "$LOG_ROOT/agrillava_stage2_preflight_4xa40.log"
test -f "$PREFLIGHT_ROOT/stage2/config.json"
touch "$AUDIT_ROOT/STAGE2_PREFLIGHT_PASS" "$AUDIT_ROOT/PREFLIGHT_PASS"

mkdir -p "$FORMAL_ROOT/stage1" "$FORMAL_ROOT/stage2"
echo "[formal] Stage 1: decontaminated feature alignment"
run_deepspeed "$((MASTER_PORT + 2))" \
  "${COMMON[@]}" \
  --deepspeed "$ZERO2" \
  --data_path "$STAGE1_DATA" \
  --image_folder "$STAGE1_IMAGES" \
  --tune_mm_mlp_adapter True \
  --num_train_epochs 1 \
  --per_device_train_batch_size 16 \
  --gradient_accumulation_steps 4 \
  --save_strategy steps \
  --save_steps 100 \
  --save_total_limit 2 \
  --learning_rate 1e-3 \
  --output_dir "$FORMAL_ROOT/stage1" \
  2>&1 | tee -a "$LOG_ROOT/agrillava_stage1_formal_flash_4xa40.log"
test -s "$FORMAL_ROOT/stage1/mm_projector.bin"
touch "$AUDIT_ROOT/STAGE1_COMPLETE"

echo "[formal] Stage 2: instruction full-finetuning with explicit projector transfer"
run_deepspeed "$((MASTER_PORT + 3))" \
  "${COMMON[@]}" \
  --deepspeed "$ZERO3" \
  --data_path "$STAGE2_DATA" \
  --image_folder "$STAGE2_IMAGES" \
  --pretrain_mm_mlp_adapter "$FORMAL_ROOT/stage1/mm_projector.bin" \
  --image_aspect_ratio pad \
  --group_by_modality_length True \
  --num_train_epochs 3 \
  --per_device_train_batch_size 2 \
  --gradient_accumulation_steps 16 \
  --save_strategy epoch \
  --save_total_limit 3 \
  --learning_rate 2e-5 \
  --output_dir "$FORMAL_ROOT/stage2" \
  2>&1 | tee -a "$LOG_ROOT/agrillava_stage2_formal_flash_4xa40.log"
test -f "$FORMAL_ROOT/stage2/config.json"
touch "$AUDIT_ROOT/STAGE2_COMPLETE" "$AUDIT_ROOT/FORMAL_TRAINING_COMPLETE"
echo "AGRILLAVA_REPRODUCTION_FORMAL=COMPLETE"
