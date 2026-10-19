#!/usr/bin/env bash
set -euo pipefail

# Download only official OpenAI CLIP runtime dependencies with fixed revisions.
ROOT=/home/remote/lichen/code/AgriMoE
DEST="$ROOT/models/baselines/runtime_dependencies"
MIRROR=https://hf-mirror.com

download_file() {
  local url=$1 output=$2
  local partial="${output}.part"
  mkdir -p "$(dirname "$output")"
  # The mirror may redirect large LFS files to its object store; curl preserves resume support.
  curl --location --fail --retry 20 --retry-delay 5 --retry-all-errors \
    --noproxy us.aws.cdn.hf.co,cdn-lfs.hf.co \
    --connect-timeout 30 --speed-limit 1024 --speed-time 300 \
    --continue-at - --output "$partial" "$url"
  mv "$partial" "$output"
}

download_clip() {
  local repo=$1 revision=$2 output=$3 expected_sha=$4
  mkdir -p "$output"
  local base="$MIRROR/$repo/resolve/$revision"
  if ! echo "$expected_sha  $output/pytorch_model.bin" | sha256sum --check --strict --status 2>/dev/null; then
    download_file "$base/pytorch_model.bin?download=true" "$output/pytorch_model.bin"
  fi
  for filename in config.json preprocessor_config.json tokenizer.json tokenizer_config.json special_tokens_map.json vocab.json merges.txt; do
    download_file "$base/$filename?download=true" "$output/$filename"
  done
  echo "$expected_sha  $output/pytorch_model.bin" | sha256sum --check --strict
}

download_clip \
  openai/clip-vit-large-patch14-336 \
  ce19dc912ca5cd21c8a653c79e251e808ccabcd1 \
  "$DEST/openai--clip-vit-large-patch14-336" \
  c6032c2e0caae3dc2d4fba35535fa6307dbb49df59c7e182b1bc4b3329b81801

download_clip \
  openai/clip-vit-large-patch14 \
  32bd64288804d66eefd0ccbe215aa642df71cc41 \
  "$DEST/openai--clip-vit-large-patch14" \
  f1a17cdbe0f36fec524f5cafb1c261ea3bbbc13e346e0f74fc9eb0460dedd0d3

echo "All fixed-revision CLIP dependencies downloaded and SHA-256 verified."
