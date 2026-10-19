#!/usr/bin/env bash
set -euo pipefail

# Freeze the BERT tokenizer/config dependency that RSGPT otherwise resolves online.
ROOT=/home/remote/lichen/code/AgriMoE
MIRROR=https://hf-mirror.com
REPO=google-bert/bert-base-uncased
REV=86b5e0934494bd15c9632b12f734a8a67f723594
DEST="$ROOT/models/baselines/runtime_dependencies/google-bert--bert-base-uncased"
BASE="$MIRROR/$REPO/resolve/$REV"

download_file() {
  local filename=$1
  local output="$DEST/$filename"
  local partial="${output}.part"
  mkdir -p "$DEST"
  until curl --location --fail --http1.1 --continue-at - \
    --connect-timeout 30 --speed-limit 1024 --speed-time 300 \
    --output "$partial" "$BASE/$filename?download=true"; do
    sleep 5
  done
  mv "$partial" "$output"
}

for filename in config.json tokenizer.json tokenizer_config.json vocab.txt; do
  download_file "$filename"
done
download_file pytorch_model.bin
echo "097417381d6c7230bd9e3557456d726de6e83245ec8b24f529f60198a67b203a  $DEST/pytorch_model.bin" \
  | sha256sum --check --strict
printf 'revision=%s\n' "$REV" > "$DEST/REVISION.txt"
