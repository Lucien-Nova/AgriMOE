#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

config=configs/formal_comparisons/stage3/w35_label_blind_development_v3.json
sha=425597d178e876b3ecc0f0832255223f7ddf1e5e002f29147e1c10e08cb5c5b5
uuid=GPU-abd59f3c-32e3-aeca-8b87-94720edc5d25
logdir=logs/w35_label_blind_development_20260906_v1
mkdir -p "$logdir"
exec 9>"$logdir/gpu1.lock"
flock -n 9
[[ $(nvidia-smi -i 1 --query-gpu=uuid --format=csv,noheader) == "$uuid" ]]
[[ -z $(nvidia-smi -i 1 --query-compute-apps=pid --format=csv,noheader) ]]
[[ ! -e outputs/w35_label_blind_development_20260906_v1 ]]
echo "$sha  $config" | sha256sum --check --status
date --iso-8601=seconds
echo "Frozen W35 Development only; physical GPU1=$uuid; no updates or Test"
sha256sum "$0" "$config" outputs/w35_isolated_runtime_20260906_v1/qwen_bridge.py
export CUDA_VISIBLE_DEVICES="$uuid"
export PYTHONPATH=.
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
exec /home/remote/anaconda3/envs/GFM/bin/python -u \
    scripts/evaluate_w35_label_blind_development.py --config "$config" --sha256 "$sha"
