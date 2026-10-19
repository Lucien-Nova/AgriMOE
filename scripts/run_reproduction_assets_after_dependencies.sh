#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/remote/lichen/code/AgriMoE
UPSTREAM_SESSION=baseline_skyeye_agrichat_deps

echo "Waiting for tmux session: $UPSTREAM_SESSION"
while tmux has-session -t "$UPSTREAM_SESSION" 2>/dev/null; do
  sleep 60
done

# Do not start the large follow-up queue if the prerequisite session ended in failure.
echo "c483374fc17b72dc61e016680345a0ff  $ROOT/models/baselines/runtime_dependencies/lavis/eva_vit_g.pth" \
  | md5sum --check --strict
declare -A ONEVISION_SHA=(
  [model-00001-of-00004.safetensors]=ad4cb27d2a3f6e987147619cf2508a5bbb1b6b4c2d5533501fcc4a287a90e5af
  [model-00002-of-00004.safetensors]=cfaed9e4ba187283a936fd6df5d55148a6de5a8416f1279778b364232c05f39a
  [model-00003-of-00004.safetensors]=86cb0bb7f7d57873b27f16fd66b54be71055e582a48ce26e30884bfb209dffd4
  [model-00004-of-00004.safetensors]=a2d1e40e47e9b524efcbbcab68e97fe4e7aadfe9a51bc14b54cc2331c48ebff6
)
ONEVISION_DIR="$ROOT/models/baselines/runtime_dependencies/llava-hf--llava-onevision-qwen2-7b-ov-hf"
for shard in "${!ONEVISION_SHA[@]}"; do
  echo "${ONEVISION_SHA[$shard]}  $ONEVISION_DIR/$shard" | sha256sum --check --strict
done

exec bash "$ROOT/AgriMoE/scripts/download_reproduction_training_assets.sh"
