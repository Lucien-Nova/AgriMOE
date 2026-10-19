#!/usr/bin/env bash
set -euo pipefail

# Extract into a new immutable staging tree so reruns cannot silently overwrite data.
ROOT=/home/remote/lichen/code/AgriMoE
RAW="$ROOT/datasets/Agri-LLaVA/raw/feature_alignment"
DEST="$ROOT/datasets/Agri-LLaVA/extracted/feature_alignment"
AUDIT="$ROOT/AgriMoE/outputs/formal_comparisons_v1/reproduction_data_audit"
UNRAR="$ROOT/tools/rarlab-unrar-7.12/unrar"
EXPECTED_IMAGES=391785

if [[ -e "$DEST" ]]; then
  echo "Refusing to reuse existing extraction directory: $DEST" >&2
  exit 2
fi

mkdir -p "$DEST" "$AUDIT"
# The system unrar-free and libarchive builds are too old for reliable RAR5
# decompression.  Use the versioned RARLab binary already frozen by SHA-256.
ionice -c3 nice -n 19 "$UNRAR" x -idq -o- -y "$RAW/Img_1.rar" "$DEST/"
echo "Img_1 RARLab extraction passed."
ionice -c3 nice -n 19 "$UNRAR" x -idq -o- -y "$RAW/Img_2.rar" "$DEST/"
echo "Img_2 RARLab extraction passed."

actual_images=$(find "$DEST" -type f \( -iname '*.jpg' -o -iname '*.jpeg' -o -iname '*.png' \) -printf '.' | wc -c)
if [[ "$actual_images" -ne "$EXPECTED_IMAGES" ]]; then
  echo "Expected $EXPECTED_IMAGES images but extracted $actual_images" >&2
  exit 3
fi

printf '%s\n' \
  "status=COMPLETE" \
  "expected_images=$EXPECTED_IMAGES" \
  "actual_images=$actual_images" \
  > "$DEST/EXTRACTION_COMPLETE.txt"
echo "Agri-LLaVA feature-alignment extraction completed with $actual_images images."
