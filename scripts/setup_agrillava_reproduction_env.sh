#!/usr/bin/env bash
set -euo pipefail

# Keep the legacy LLaVA dependency stack isolated from AgriMoE's GFM runtime.
ROOT=/home/remote/lichen/code/AgriMoE
ENV_NAME=agrillava_repro
CONDA=/home/remote/anaconda3/bin/conda
REPO="$ROOT/third_party/baselines/stage2_vlm/agri_llava"

if ! "$CONDA" env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  "$CONDA" create -n "$ENV_NAME" python=3.10 pip -y
fi

PYTHON="/home/remote/anaconda3/envs/$ENV_NAME/bin/python"
CUDA_METADATA_HOME="$ROOT/models/baselines/runtime_dependencies/cuda_metadata_stub_12_1"
"$PYTHON" -m pip install --upgrade 'pip<25.3'
"$PYTHON" -m pip install \
  torch==2.1.2 torchvision==0.16.2 \
  --index-url https://download.pytorch.org/whl/cu121
# Torch 2.1 and DeepSpeed 0.12 predate NumPy 2, while recent Setuptools no longer
# exposes pkg_resources. Freeze both compatibility boundaries before metadata build.
"$PYTHON" -m pip install \
  numpy==1.26.4 setuptools==80.9.0 wheel==0.45.1
# This server exposes the CUDA driver but not nvcc. DeepSpeed 0.12.6 queries nvcc
# even with custom-op compilation disabled, so provide version metadata only.
mkdir -p "$CUDA_METADATA_HOME/bin"
cat > "$CUDA_METADATA_HOME/bin/nvcc" <<'EOF'
#!/usr/bin/env bash
echo "nvcc: NVIDIA (R) Cuda compiler driver"
echo "Cuda compilation tools, release 12.1, V12.1.105"
EOF
chmod +x "$CUDA_METADATA_HOME/bin/nvcc"
CUDA_HOME="$CUDA_METADATA_HOME" DS_BUILD_OPS=0 "$PYTHON" -m pip install \
  deepspeed==0.12.6 --no-build-isolation
DS_BUILD_OPS=0 "$PYTHON" -m pip install \
  -e "$REPO" --no-build-isolation --no-deps
# The official package also declares Gradio and markdown2[all] for its demo UI.
# They are unrelated to training and pull an incompatible wavedrom build, so the
# reproduction environment installs only the dependencies imported by training.
"$PYTHON" -m pip install \
  transformers==4.37.2 tokenizers==0.15.1 sentencepiece==0.1.99 \
  shortuuid==1.0.13 accelerate==0.21.0 pydantic==2.10.6 \
  scikit-learn==1.2.2 requests==2.31.0 httpx==0.24.0 \
  einops==0.6.1 einops-exts==0.0.4 timm==0.6.13 ninja==1.13.0 \
  protobuf==4.25.8
# The smoke and registered reproduction use BF16 rather than 4/8-bit loading.
# Keep PEFT pinned, but remove legacy bitsandbytes 0.42 because it cannot resolve
# the driver-only CUDA 12.1 runtime on this server and is not used by training.
"$PYTHON" -m pip install peft==0.7.1
"$PYTHON" -m pip uninstall -y bitsandbytes || true

"$PYTHON" - <<'PY'
import accelerate
import deepspeed
import peft
import tokenizers
import torch
import torchvision
import transformers

print("torch", torch.__version__, "cuda", torch.version.cuda)
print("torchvision", torchvision.__version__)
print("transformers", transformers.__version__)
print("tokenizers", tokenizers.__version__)
print("accelerate", accelerate.__version__)
print("deepspeed", deepspeed.__version__)
print("peft", peft.__version__)
PY

touch "$ROOT/AgriMoE/outputs/formal_comparisons_v1/reproduction_data_audit/AGRILLAVA_ENV_READY"
