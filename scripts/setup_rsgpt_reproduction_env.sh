#!/usr/bin/env bash
set -euo pipefail

# RSGPT's original environment is old; isolate a compatible reproducible stack.
ROOT=/home/remote/lichen/code/AgriMoE
ENV_NAME=rsgpt_repro
CONDA=/home/remote/anaconda3/bin/conda

if ! "$CONDA" env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  "$CONDA" create -n "$ENV_NAME" python=3.9 pip -y
fi

PYTHON="/home/remote/anaconda3/envs/$ENV_NAME/bin/python"
"$PYTHON" -m pip install --upgrade 'pip<25.3'
"$PYTHON" -m pip install \
  torch==2.1.2 torchvision==0.16.2 \
  --index-url https://download.pytorch.org/whl/cu121
"$PYTHON" -m pip install \
  numpy==1.24.4 scipy==1.10.1 scikit-learn==1.2.2 \
  transformers==4.28.0 tokenizers==0.13.2 accelerate==0.16.0 \
  timm==0.6.13 omegaconf==2.3.0 iopath==0.1.10 \
  opencv-python-headless==4.7.0.72 decord==0.6.0 webdataset==0.2.48 \
  pycocotools==2.0.6 einops==0.6.1 pyyaml==6.0 pandas==2.0.3 \
  tqdm==4.64.1 packaging==23.0 sentencepiece==0.2.1

"$PYTHON" - <<'PY'
import accelerate
import cv2
import decord
import sentencepiece
import timm
import torch
import torchvision
import transformers

print("torch", torch.__version__, "cuda", torch.version.cuda)
print("torchvision", torchvision.__version__)
print("transformers", transformers.__version__)
print("accelerate", accelerate.__version__)
print("timm", timm.__version__)
print("opencv", cv2.__version__)
print("decord", decord.__version__)
print("sentencepiece", sentencepiece.__version__)
PY

touch "$ROOT/AgriMoE/outputs/formal_comparisons_v1/reproduction_data_audit/RSGPT_ENV_READY"
