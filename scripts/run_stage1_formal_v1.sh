#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/remote/lichen/code/AgriMoE
PROJECT="$ROOT/AgriMoE"
PYTHON=/home/remote/anaconda3/envs/GFM/bin/python
TORCHRUN=/home/remote/anaconda3/envs/GFM/bin/torchrun
OUTPUT="$PROJECT/outputs/stage1_formal_v1"
MANIFEST="$ROOT/datasets/BigEarthNet-S2/manifests/stage1_formal_v1.json"
HSI_MANIFEST="$ROOT/datasets/whu_hi/manifests/longkou_stage1_formal_train_v1.json"
DOFA_CHECKPOINT="$ROOT/DOFA/checkpoints/hf_repo/DOFA_ViT_base_e100.pth"
GPU_IDS=""
WORLD_SIZE=0
ACCUMULATION_STEPS=0

mkdir -p "$OUTPUT/logs"
cd "$PROJECT"

echo "QUEUE_START $(date -Is)"
while [[ ! -f "$OUTPUT/extraction_complete.marker" ]]; do
  file_count=$(find "$ROOT/datasets/BigEarthNet-S2/stage1_formal_v1" -type f | wc -l)
  echo "WAIT_EXTRACTION $(date -Is) files=$file_count"
  sleep 300
done

echo "AUDIT_START $(date -Is)"
printf '%s  %s\n' \
  a24b0b1dd049bd529e4b6fd78f120f8b2ee5b01612adef42c99975de00e1a022 \
  "$MANIFEST" | sha256sum -c -
printf '%s  %s\n' \
  054ca4293a9ec6f893153a5506d886ea61d0a5ac89523e2d27d89d284980d176 \
  "$HSI_MANIFEST" | sha256sum -c -
printf '%s  %s\n' \
  4720985e42b918ac0307009eb06121a3435d9bbce6fd95446f84824a538165b1 \
  "$DOFA_CHECKPOINT" | sha256sum -c -
"$PYTHON" scripts/audit_bigearthnet_stage1_extraction.py \
  --manifest "$MANIFEST" \
  --output "$OUTPUT/extraction_audit.json"
echo "AUDIT_COMPLETE $(date -Is)"

wait_for_gpus() {
  while true; do
    mapfile -t gpu_rows < <(
      nvidia-smi --query-gpu=index,memory.free,utilization.gpu \
        --format=csv,noheader,nounits
    )
    eligible=()
    for row in "${gpu_rows[@]}"; do
      IFS=',' read -r index free_memory utilization <<< "$row"
      index=${index// /}
      free_memory=${free_memory// /}
      utilization=${utilization// /}
      if (( free_memory >= 30000 && utilization <= 20 )); then
        eligible+=("$utilization:$index")
      fi
    done
    mapfile -t eligible < <(printf '%s\n' "${eligible[@]}" | sort -t: -k1,1n)
    if (( ${#eligible[@]} >= 3 )); then
      selected=()
      for candidate in "${eligible[@]:0:3}"; do
        selected+=("${candidate#*:}")
      done
      WORLD_SIZE=3
      ACCUMULATION_STEPS=2
    elif (( ${#eligible[@]} >= 2 )); then
      selected=()
      for candidate in "${eligible[@]:0:2}"; do
        selected+=("${candidate#*:}")
      done
      WORLD_SIZE=2
      ACCUMULATION_STEPS=3
    else
      echo "WAIT_GPUS $(date -Is) eligible=${eligible[*]} snapshot=${gpu_rows[*]}"
      sleep 300
      continue
    fi
    if (( ${#selected[@]} >= 2 )); then
      GPU_IDS=$(IFS=,; echo "${selected[*]}")
      echo "GPUS_READY $(date -Is) ids=$GPU_IDS world_size=$WORLD_SIZE accumulation=$ACCUMULATION_STEPS"
      return
    fi
  done
}

check_collective() {
  echo "COLLECTIVE_PREFLIGHT_START $(date -Is) ids=$GPU_IDS world_size=$WORLD_SIZE"
  CUDA_VISIBLE_DEVICES="$GPU_IDS" NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 \
    "$TORCHRUN" --standalone --nproc_per_node="$WORLD_SIZE" \
    scripts/check_ddp_collective.py
  echo "COLLECTIVE_PREFLIGHT_COMPLETE $(date -Is)"
}

COMMON_ARGS=(
  --mode unified-real
  --visual-backbone dofa
  --manifest "$MANIFEST"
  --hsi-manifest "$HSI_MANIFEST"
  --dofa-checkpoint "$DOFA_CHECKPOINT"
  --dofa-source-root "$ROOT/DOFA"
  --batch-size 2
  --max-samples 0
  --validation
  --validation-max-samples 0
  --workers 4
  --learning-rate 1e-4
  --dofa-last-block-lr 1e-5
  --dofa-patch-embed-lr 5e-6
  --weight-decay 0.05
  --scheduler cosine
  --warmup-ratio 0.05
  --min-learning-rate 1e-6
  --reconstruction-weight 1.0
  --spectral-angle-weight 0.2
  --contrastive-weight 0.1
  --amp-dtype bfloat16
  --log-every 50
  --seed 20260727
)

wait_for_gpus
PREFLIGHT="$OUTPUT/formal_data_preflight"
if [[ ! -f "$PREFLIGHT/checkpoint_best.pt" ]]; then
  echo "PREFLIGHT_START $(date -Is)"
  CUDA_VISIBLE_DEVICES=1 "$PYTHON" scripts/train_stage1.py \
    "${COMMON_ARGS[@]}" \
    --stage1-phase a --output-dir "$PREFLIGHT" --epochs 1 \
    --accumulation-steps 1 \
    --max-samples 8 --validation-max-samples 8 \
    2>&1 | tee "$OUTPUT/logs/formal_data_preflight.log"
  echo "PREFLIGHT_COMPLETE $(date -Is)"
fi

if [[ ! -f "$OUTPUT/formal_ddp_preflight/checkpoint_best.pt" ]]; then
  echo "DDP_PREFLIGHT_START $(date -Is) ids=$GPU_IDS"
  CUDA_VISIBLE_DEVICES="$GPU_IDS" NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 \
    "$TORCHRUN" --standalone --nproc_per_node="$WORLD_SIZE" \
    scripts/train_stage1.py "${COMMON_ARGS[@]}" \
    --stage1-phase a --output-dir "$OUTPUT/formal_ddp_preflight" --epochs 1 \
    --accumulation-steps 1 --max-samples 8 --validation-max-samples 8 --log-every 1 \
    2>&1 | tee "$OUTPUT/logs/formal_ddp_preflight_p2p_disabled.log"
  echo "DDP_PREFLIGHT_COMPLETE $(date -Is)"
fi

PHASE_A="$OUTPUT/seed_20260727/phase_a"
mkdir -p "$PHASE_A"
phase_a_lines=0
if [[ -f "$PHASE_A/history.jsonl" ]]; then
  phase_a_lines=$(wc -l < "$PHASE_A/history.jsonl")
fi
if (( phase_a_lines < 10 )); then
  phase_a_resume=()
  if [[ -f "$PHASE_A/checkpoint_last.pt" ]]; then
    phase_a_resume=(--resume "$PHASE_A/checkpoint_last.pt")
  fi
  echo "PHASE_A_START $(date -Is) resume=${#phase_a_resume[@]}"
  CUDA_VISIBLE_DEVICES="$GPU_IDS" NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 \
    "$TORCHRUN" --standalone --nproc_per_node="$WORLD_SIZE" \
    scripts/train_stage1.py "${COMMON_ARGS[@]}" \
    --stage1-phase a --output-dir "$PHASE_A" --epochs 10 \
    --accumulation-steps "$ACCUMULATION_STEPS" \
    "${phase_a_resume[@]}" \
    2>&1 | tee -a "$OUTPUT/logs/phase_a.log"
fi
test -f "$PHASE_A/checkpoint_best.pt"
sha256sum "$PHASE_A/checkpoint_best.pt" > "$PHASE_A/checkpoint_best.sha256"
echo "PHASE_A_COMPLETE $(date -Is)"

PHASE_B="$OUTPUT/seed_20260727/phase_b"
mkdir -p "$PHASE_B"
phase_b_lines=0
if [[ -f "$PHASE_B/history.jsonl" ]]; then
  phase_b_lines=$(wc -l < "$PHASE_B/history.jsonl")
fi
phase_b_failures=0
while (( phase_b_lines < 90 )); do
  phase_b_state=(--initial-weights "$PHASE_A/checkpoint_best.pt")
  if [[ -f "$PHASE_B/checkpoint_last.pt" ]]; then
    phase_b_state=(--resume "$PHASE_B/checkpoint_last.pt")
  fi
  wait_for_gpus
  check_collective
  echo "PHASE_B_START $(date -Is) resume_or_initial=${phase_b_state[0]} world_size=$WORLD_SIZE accumulation=$ACCUMULATION_STEPS"
  set +e
  CUDA_VISIBLE_DEVICES="$GPU_IDS" NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 \
    "$TORCHRUN" --standalone --nproc_per_node="$WORLD_SIZE" \
    scripts/train_stage1.py "${COMMON_ARGS[@]}" \
    --stage1-phase b --output-dir "$PHASE_B" --epochs 90 \
    --accumulation-steps "$ACCUMULATION_STEPS" \
    "${phase_b_state[@]}" \
    2>&1 | tee -a "$OUTPUT/logs/phase_b.log"
  phase_b_status=${PIPESTATUS[0]}
  set -e
  phase_b_lines=$(wc -l < "$PHASE_B/history.jsonl")
  if (( phase_b_status == 0 )); then
    break
  fi
  phase_b_failures=$((phase_b_failures + 1))
  echo "PHASE_B_RETRY $(date -Is) status=$phase_b_status completed_epochs=$phase_b_lines failure=$phase_b_failures/3"
  if (( phase_b_failures >= 3 )); then
    echo "PHASE_B_ABORT $(date -Is) repeated_failures=$phase_b_failures"
    exit "$phase_b_status"
  fi
  sleep 300
done
test -f "$PHASE_B/checkpoint_best.pt"
sha256sum "$PHASE_B/checkpoint_best.pt" > "$PHASE_B/checkpoint_best.sha256"
echo "STAGE1_FORMAL_COMPLETE $(date -Is)"
