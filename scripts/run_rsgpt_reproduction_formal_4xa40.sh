#!/usr/bin/env bash
set -euo pipefail

# Execute a four-GPU effective-batch preflight, then the frozen five-epoch run.
ROOT=/home/remote/lichen/code/AgriMoE
CODE="$ROOT/AgriMoE"
REPO="$ROOT/models/baselines/manual_uploads/stage2_vlm/rsgpt/RSGPT-main/RSGPT-main"
PYTHON=/home/remote/anaconda3/envs/rsgpt_repro/bin/python
GPU_IDS=${GPU_IDS:-1,2,3,4}
MASTER_PORT=${MASTER_PORT:-29641}
PREFLIGHT_CONFIG="$CODE/configs/formal_comparisons/stage2/rsgpt_reproduction_preflight_4xa40.yaml"
FORMAL_CONFIG="$CODE/configs/formal_comparisons/stage2/rsgpt_reproduction_formal_4xa40.yaml"
PREFLIGHT_ROOT="$CODE/outputs/formal_comparisons_v1/reproduction_preflight/rsgpt_4xa40"
FORMAL_ROOT="$CODE/outputs/formal_comparisons_v1/reproduction_formal/rsgpt"
AUDIT_ROOT="$CODE/outputs/formal_comparisons_v1/reproduction_formal/rsgpt_audit"
LOG_ROOT="$CODE/logs/formal_comparisons_v1/reproduction_formal"
BERT="$ROOT/models/baselines/runtime_dependencies/google-bert--bert-base-uncased"
EVA="$ROOT/models/baselines/runtime_dependencies/lavis/eva_vit_g.pth"
INSTRUCTBLIP="$ROOT/models/baselines/runtime_dependencies/lavis/instruct_blip_vicuna13b_trimmed.pth"
VICUNA="$ROOT/models/baselines/runtime_dependencies/lmsys--vicuna-13b-v1.5"
DATA="$REPO/dataset/RSICap/captions.json"
TORCH_CACHE="$ROOT/models/baselines/runtime_dependencies/torch_cache"

mkdir -p "$AUDIT_ROOT" "$LOG_ROOT" "$TORCH_CACHE/hub/checkpoints"
test -x "$PYTHON"
test -f "$BERT/pytorch_model.bin"
test -f "$EVA"
test -f "$INSTRUCTBLIP"
test -f "$VICUNA/config.json"
test -f "$DATA"
test -f "$CODE/outputs/formal_comparisons_v1/reproduction_smoke/rsgpt/SMOKE_COMPLETE"

# Refuse to mix a new formal reproduction with any previous attempt.
if [[ -e "$FORMAL_ROOT" ]]; then
  echo "refusing to overwrite existing formal output: $FORMAL_ROOT" >&2
  exit 3
fi

# Lock known upstream artifacts before allocating four GPUs.
echo 'd27adf9c92caa730fb69e149ec28e524' " $INSTRUCTBLIP" | md5sum --check --strict
echo 'e9b54ba4bf8f87c6129f1e35c63d1ed248971d827ee5559f1a3bb48b39e43187' " $VICUNA/pytorch_model-00001-of-00003.bin" | sha256sum --check --strict
echo 'ade40ae3180cbe5553278edb8e61ff4f2059f62be12b06f253b373838c199221' " $VICUNA/pytorch_model-00002-of-00003.bin" | sha256sum --check --strict
echo 'b4bd8cf2ab7e7bf22aaaf9b35ec5d41602d83f5a97bb82e17662ffe0a20ab215' " $VICUNA/pytorch_model-00003-of-00003.bin" | sha256sum --check --strict

if [[ $("$PYTHON" -c 'import json,sys; print(len(json.load(open(sys.argv[1]))["annotations"]))' "$DATA") -ne 2585 ]]; then
  echo "RSGPT training manifest must contain exactly 2,585 records" >&2
  exit 4
fi

# Permit only genuinely idle cards; this protects other users' jobs.
IFS=',' read -ra GPU_ARRAY <<< "$GPU_IDS"
if [[ ${#GPU_ARRAY[@]} -ne 4 ]]; then
  echo "exactly four GPU IDs are required" >&2
  exit 5
fi
for gpu_id in "${GPU_ARRAY[@]}"; do
  used_mib=$(nvidia-smi --id="$gpu_id" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
  if (( used_mib > 1024 )); then
    echo "GPU $gpu_id is not idle: ${used_mib} MiB used" >&2
    exit 6
  fi
done

ln -sfn "$EVA" "$TORCH_CACHE/hub/checkpoints/eva_vit_g.pth"
rm -rf "$PREFLIGHT_ROOT"

# This host's PCIe P2P/IPC collective path stalls after NCCL communicator
# initialization. A four-rank all-reduce probe passed with local SHM/Socket.
export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1
export NCCL_SOCKET_IFNAME=lo

cat > "$AUDIT_ROOT/launch_lock.txt" <<EOF
identity=RSGPT reproduction
seed=42
gpu_ids=$GPU_IDS
reference_world_size=8
actual_world_size=4
micro_batch_per_gpu=2
gradient_accumulation=8
effective_global_batch=64
micro_iters_per_epoch=320
optimizer_updates_per_epoch=40
epochs=5
training_records=2585
sample_exposures_per_epoch=2560
master_port=$MASTER_PORT
nccl_p2p_disable=$NCCL_P2P_DISABLE
nccl_ib_disable=$NCCL_IB_DISABLE
nccl_socket_ifname=$NCCL_SOCKET_IFNAME
started_at=$(date --iso-8601=seconds)
EOF
sha256sum "$PREFLIGHT_CONFIG" "$FORMAL_CONFIG" "$0" \
  "$REPO/rsgpt/tasks/base_task.py" "$REPO/rsgpt/runners/runner_base.py" \
  "$DATA" > "$AUDIT_ROOT/code_and_manifest_sha256.txt"

cd "$REPO"
export CUDA_VISIBLE_DEVICES="$GPU_IDS"
export RSGPT_BERT_MODEL="$BERT"
export TORCH_HOME="$TORCH_CACHE"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128

echo "[preflight] checking one effective global-batch-64 optimizer update"
"$PYTHON" -m torch.distributed.run \
  --nproc_per_node=4 --master_port="$MASTER_PORT" \
  train.py --cfg-path "$PREFLIGHT_CONFIG" \
  2>&1 | tee "$LOG_ROOT/rsgpt_preflight_4xa40.log"

preflight_checkpoint=$(find "$PREFLIGHT_ROOT" -type f -name 'checkpoint_0.pth' -print -quit)
test -n "$preflight_checkpoint"
touch "$AUDIT_ROOT/PREFLIGHT_PASS"

echo "[formal] starting frozen five-epoch RSGPT reproduction"
"$PYTHON" -m torch.distributed.run \
  --nproc_per_node=4 --master_port="$MASTER_PORT" \
  train.py --cfg-path "$FORMAL_CONFIG" \
  2>&1 | tee "$LOG_ROOT/rsgpt_formal_4xa40.log"

checkpoint_count=$(find "$FORMAL_ROOT" -type f -name 'checkpoint_*.pth' | wc -l)
if [[ "$checkpoint_count" -ne 5 ]]; then
  echo "expected five epoch checkpoints, found $checkpoint_count" >&2
  exit 7
fi
touch "$AUDIT_ROOT/FORMAL_TRAINING_COMPLETE"
echo "RSGPT_REPRODUCTION_FORMAL=COMPLETE checkpoints=$checkpoint_count"
