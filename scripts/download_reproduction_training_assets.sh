#!/usr/bin/env bash
set -euo pipefail

# Download fixed-revision assets required for RSGPT and Agri-LLaVA reproductions.
ROOT=/home/remote/lichen/code/AgriMoE
MIRROR=https://hf-mirror.com
RUNTIME="$ROOT/models/baselines/runtime_dependencies"
DATASETS="$ROOT/datasets"

download_file() {
  local url=$1 output=$2
  local partial="${output}.part"
  mkdir -p "$(dirname "$output")"

  # Do not use curl's in-process retry for very large files.  On a broken
  # connection curl rolls the output back to the size at process start, which
  # discarded several gigabytes from Img_2.rar.  A fresh curl process observes
  # the latest partial size and therefore preserves every completed byte range.
  until curl --location --fail --http1.1 \
    --noproxy us.aws.cdn.hf.co,cdn-lfs.hf.co \
    --connect-timeout 30 --speed-limit 1024 --speed-time 300 \
    --continue-at - --output "$partial" "$url"; do
    echo "Transfer interrupted; preserving $(stat -c %s "$partial" 2>/dev/null || echo 0) bytes before retry."
    sleep 5
  done
  mv "$partial" "$output"
}

download_sha256() {
  local url=$1 output=$2 expected_sha=$3
  if ! echo "$expected_sha  $output" | sha256sum --check --status 2>/dev/null; then
    download_file "$url" "$output"
  fi
  echo "$expected_sha  $output" | sha256sum --check --strict
}

# RSGPT initializes its trainable Q-Former/bridge from the official InstructBLIP checkpoint.
INSTRUCTBLIP_DIR="$RUNTIME/lavis"
INSTRUCTBLIP="$INSTRUCTBLIP_DIR/instruct_blip_vicuna13b_trimmed.pth"
if ! echo "d27adf9c92caa730fb69e149ec28e524  $INSTRUCTBLIP" | md5sum --check --status 2>/dev/null; then
  download_file \
    "https://storage.googleapis.com/sfr-vision-language-research/LAVIS/models/InstructBLIP/instruct_blip_vicuna13b_trimmed.pth" \
    "$INSTRUCTBLIP"
fi
echo "d27adf9c92caa730fb69e149ec28e524  $INSTRUCTBLIP" | md5sum --check --strict
sha256sum "$INSTRUCTBLIP" > "$INSTRUCTBLIP.sha256"

# RSGPT's released training config is specifically tied to Vicuna-13B.  The
# Vicuna-7B base downloaded below belongs to Agri-LLaVA and is not a compatible
# substitute for the 13B InstructBLIP initialization.
RSGPT_VICUNA_REPO=lmsys/vicuna-13b-v1.5
RSGPT_VICUNA_REV=c8327bf999adbd2efe2e75f6509fa01436100dc2
RSGPT_VICUNA_DIR="$RUNTIME/lmsys--vicuna-13b-v1.5"
RSGPT_VICUNA_BASE="$MIRROR/$RSGPT_VICUNA_REPO/resolve/$RSGPT_VICUNA_REV"
download_sha256 "$RSGPT_VICUNA_BASE/pytorch_model-00001-of-00003.bin?download=true" \
  "$RSGPT_VICUNA_DIR/pytorch_model-00001-of-00003.bin" \
  e9b54ba4bf8f87c6129f1e35c63d1ed248971d827ee5559f1a3bb48b39e43187
download_sha256 "$RSGPT_VICUNA_BASE/pytorch_model-00002-of-00003.bin?download=true" \
  "$RSGPT_VICUNA_DIR/pytorch_model-00002-of-00003.bin" \
  ade40ae3180cbe5553278edb8e61ff4f2059f62be12b06f253b373838c199221
download_sha256 "$RSGPT_VICUNA_BASE/pytorch_model-00003-of-00003.bin?download=true" \
  "$RSGPT_VICUNA_DIR/pytorch_model-00003-of-00003.bin" \
  b4bd8cf2ab7e7bf22aaaf9b35ec5d41602d83f5a97bb82e17662ffe0a20ab215
for filename in config.json generation_config.json pytorch_model.bin.index.json special_tokens_map.json tokenizer.model tokenizer_config.json; do
  download_file "$RSGPT_VICUNA_BASE/$filename?download=true" "$RSGPT_VICUNA_DIR/$filename"
done

# Agri-LLaVA did not freeze a base repo; this revision is the pre-registered LLaVA-v1.5-compatible candidate.
VICUNA_REPO=lmsys/vicuna-7b-v1.5
VICUNA_REV=3321f76e3f527bd14065daf69dad9344000a201d
VICUNA_DIR="$RUNTIME/lmsys--vicuna-7b-v1.5"
VICUNA_BASE="$MIRROR/$VICUNA_REPO/resolve/$VICUNA_REV"
download_sha256 "$VICUNA_BASE/pytorch_model-00001-of-00002.bin?download=true" \
  "$VICUNA_DIR/pytorch_model-00001-of-00002.bin" \
  4133d2fcc5f31286881ea50806d95b721d016b533036a99dedce3f8fe88520e6
download_sha256 "$VICUNA_BASE/pytorch_model-00002-of-00002.bin?download=true" \
  "$VICUNA_DIR/pytorch_model-00002-of-00002.bin" \
  d261d3c35e92d3070d1e61ed821ebfca812a847d2a880757d82728acf005c5ac
for filename in config.json generation_config.json pytorch_model.bin.index.json special_tokens_map.json tokenizer.model tokenizer_config.json; do
  download_file "$VICUNA_BASE/$filename?download=true" "$VICUNA_DIR/$filename"
done

# Stage 1: full feature-alignment archives and annotations.
FEATURE_REPO=Agri-LLaVA-Anonymous/Agricultural_pests_and_diseases_feature_alignment_data
FEATURE_REV=11c50f85489d9d2c6216ffb3e4dec828df67206d
FEATURE_DIR="$DATASETS/Agri-LLaVA/raw/feature_alignment"
FEATURE_BASE="$MIRROR/datasets/$FEATURE_REPO/resolve/$FEATURE_REV"
download_sha256 "$FEATURE_BASE/Img_1.rar?download=true" "$FEATURE_DIR/Img_1.rar" \
  596ce7270bab6fb80372ebaa9b33c26806d62e8baf9d6e9c0a29f44d96e1fe70
download_sha256 "$FEATURE_BASE/Img_2.rar?download=true" "$FEATURE_DIR/Img_2.rar" \
  2a5247586222e92f09cb493528885a04d2e2d5053e1c7226847a1da39629a78a
download_sha256 "$FEATURE_BASE/agri_llava_pretrain.json?download=true" "$FEATURE_DIR/agri_llava_pretrain.json" \
  cf02f9e3a2be3d76b8dc034489cd0c50bb0bf6a2d74b4e65c818e2e9041c88b7

# Stage 2: full instruction-tuning archive and annotations; the optional 1K subset is intentionally excluded.
INSTRUCTION_REPO=Agri-LLaVA-Anonymous/Agricultural_pests_and_diseases_instruction_tuning_data
INSTRUCTION_REV=cf8753b0c558ec67632b44450215558d58b9c93f
INSTRUCTION_DIR="$DATASETS/Agri-LLaVA/raw/instruction_tuning"
INSTRUCTION_BASE="$MIRROR/datasets/$INSTRUCTION_REPO/resolve/$INSTRUCTION_REV"
download_sha256 "$INSTRUCTION_BASE/Img.rar?download=true" "$INSTRUCTION_DIR/Img.rar" \
  b367d292d38df952796349d99560c08db1134778138531051384f075cfc320fd
download_sha256 "$INSTRUCTION_BASE/agri_llava_instruction_tuning.json?download=true" \
  "$INSTRUCTION_DIR/agri_llava_instruction_tuning.json" \
  caf45b2c3f1d2bb2aac4a13576758cf5d7707dea9b888d2ed6a8cbfdf9634d85

printf '%s\n' \
  "feature_revision=$FEATURE_REV" \
  "instruction_revision=$INSTRUCTION_REV" \
  "vicuna_revision=$VICUNA_REV" \
  "rsgpt_vicuna_revision=$RSGPT_VICUNA_REV" \
  > "$DATASETS/Agri-LLaVA/raw/DOWNLOAD_REVISIONS.txt"
echo "RSGPT and Agri-LLaVA reproduction training assets are downloaded and verified."
