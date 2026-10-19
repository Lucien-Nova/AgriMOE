#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo "usage: $0 PHYSICAL_GPU SEED" >&2
  exit 2
fi

ROOT=/home/remote/lichen/code/AgriMoE/AgriMoE
PYTHON=/home/remote/anaconda3/envs/GFM/bin/python
CONFIG=configs/formal_comparisons/stage2/external_track_c_agrillava_formal_test_v1.json
CONFIG_SHA256=692b6a9c5812174b28afe50bd0c0a609af9e66ad50e2dc3a7e7f091c1f199603
GPU=$1
SEED=$2

case "$GPU:$SEED" in
  2:20260911) GPU_UUID=GPU-dbb4587e-0877-e8d9-dd1c-a1745db5d1f0 ;;
  3:20260912) GPU_UUID=GPU-7908f748-7881-e0b3-8f8a-2072cefa1d75 ;;
  4:20260913) GPU_UUID=GPU-a680361b-b871-e0f3-0e03-2e317749d1b6 ;;
  *) echo "unregistered Agri-LLaVA GPU/seed lane: $GPU:$SEED" >&2; exit 2 ;;
esac

cd "$ROOT"
[[ "$(sha256sum "$CONFIG" | awk '{print $1}')" == "$CONFIG_SHA256" ]] || {
  echo "Agri-LLaVA formal Test registration changed" >&2
  exit 3
}
[[ -f "outputs/formal_comparisons_v1/track_c_formal/agrillava_reproduction_decontaminated_formal_seed${SEED}_v1/formal_training_summary.json" ]] || {
  echo "validated Agri-LLaVA formal training summary is required" >&2
  exit 4
}

export CUDA_VISIBLE_DEVICES="$GPU_UUID"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONPATH=.
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

"$PYTHON" -m scripts.run_external_track_c_agrillava_formal_test \
  --config "$CONFIG" \
  --sha256 "$CONFIG_SHA256" \
  --seed "$SEED"
