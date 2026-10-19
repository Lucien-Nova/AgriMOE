#!/usr/bin/env bash
set -euo pipefail

# Download the official SkyEye visual encoder dependency and AgriChat base model.
ROOT=/home/remote/lichen/code/AgriMoE
MIRROR=https://hf-mirror.com
RUNTIME="$ROOT/models/baselines/runtime_dependencies"
ONEVISION_REPO=llava-hf/llava-onevision-qwen2-7b-ov-hf
ONEVISION_REV=0d50680527681998e456c7b78950205bedd8a068
ONEVISION_DIR="$RUNTIME/llava-hf--llava-onevision-qwen2-7b-ov-hf"
EVA_DIR="$RUNTIME/lavis"

download_file() {
  local url=$1 output=$2
  local partial="${output}.part"
  mkdir -p "$(dirname "$output")"
  # Hugging Face metadata uses the mirror; signed CDN payloads bypass the unstable local proxy.
  curl --location --fail --retry 30 --retry-delay 5 --retry-all-errors \
    --noproxy us.aws.cdn.hf.co,cdn-lfs.hf.co \
    --connect-timeout 30 --speed-limit 1024 --speed-time 300 \
    --continue-at - --output "$partial" "$url"
  mv "$partial" "$output"
}

mkdir -p "$EVA_DIR"
if ! echo "c483374fc17b72dc61e016680345a0ff  $EVA_DIR/eva_vit_g.pth" | md5sum --check --status 2>/dev/null; then
  download_file \
    "https://storage.googleapis.com/sfr-vision-language-research/LAVIS/models/BLIP2/eva_vit_g.pth" \
    "$EVA_DIR/eva_vit_g.pth"
fi
echo "c483374fc17b72dc61e016680345a0ff  $EVA_DIR/eva_vit_g.pth" | md5sum --check --strict
sha256sum "$EVA_DIR/eva_vit_g.pth"

declare -A SHARD_SHA=(
  [model-00001-of-00004.safetensors]=ad4cb27d2a3f6e987147619cf2508a5bbb1b6b4c2d5533501fcc4a287a90e5af
  [model-00002-of-00004.safetensors]=cfaed9e4ba187283a936fd6df5d55148a6de5a8416f1279778b364232c05f39a
  [model-00003-of-00004.safetensors]=86cb0bb7f7d57873b27f16fd66b54be71055e582a48ce26e30884bfb209dffd4
  [model-00004-of-00004.safetensors]=a2d1e40e47e9b524efcbbcab68e97fe4e7aadfe9a51bc14b54cc2331c48ebff6
)

base="$MIRROR/$ONEVISION_REPO/resolve/$ONEVISION_REV"
for shard in model-00001-of-00004.safetensors model-00002-of-00004.safetensors model-00003-of-00004.safetensors model-00004-of-00004.safetensors; do
  if ! echo "${SHARD_SHA[$shard]}  $ONEVISION_DIR/$shard" | sha256sum --check --status 2>/dev/null; then
    download_file "$base/$shard?download=true" "$ONEVISION_DIR/$shard"
  fi
  echo "${SHARD_SHA[$shard]}  $ONEVISION_DIR/$shard" | sha256sum --check --strict
done

for filename in \
  added_tokens.json chat_template.json config.json generation_config.json \
  merges.txt model.safetensors.index.json preprocessor_config.json processor_config.json \
  special_tokens_map.json tokenizer.json tokenizer_config.json \
  video_preprocessor_config.json video_processor/preprocessor_config.json vocab.json; do
  download_file "$base/$filename?download=true" "$ONEVISION_DIR/$filename"
done

echo "EVA ViT-G and the fixed-revision AgriChat OneVision base are locally complete."
