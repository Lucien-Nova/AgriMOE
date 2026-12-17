# AgriMoE

This repository contains the AgriMoE model implementation, dataset loaders, training code, and configuration templates. Data files, pretrained weights, checkpoints, caches, and generated run artifacts are obtained or created separately and are not included.

## Code layout

- `agrimoe/data` contains the BigEarthNet, WHU-Hi, CDDM, and PlantExpertVQA readers and collators.
- `agrimoe/models` contains the Stage-1 visual encoder, Query-Former, Qwen bridge, and four-expert Top-2 residual MoE.
- `agrimoe/trainers` and `agrimoe/training` contain the optimization loops, checkpoint handling, and data preparation helpers.
- `scripts/train_stage1.py` trains the two Stage-1 phases with PyTorch Distributed Data Parallel.
- `scripts/train_stage2a.py` trains the Query-Former/language bridge.
- `scripts/train_stage2b.py` runs the modality-isolated adaptation worker.
- `scripts/train_moe.py` trains the Qwen bridge with routed residual experts.
- `scripts/train_stage2c.py` and `scripts/train_stage2d.py` run the two LoRA continuation recipes from the same MoE parent checkpoint. They are alternative data schedules, not sequential checkpoints.
- `configs` contains portable model, training, and comparison-model configurations.
- `DATA_AVAILABILITY.md` lists dataset and model source pages and access notes.

## Environment

The project targets Python 3.9 or later and a CUDA-enabled PyTorch build. Install the editable package and training dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

Install the DOFA source code and pretrained weights separately. Set local asset roots through environment variables:

```bash
export DATA_ROOT=/path/to/agriculture-data
export MODEL_ROOT=/path/to/language-models
export DOFA_ROOT=/path/to/DOFA
export DOFA_CHECKPOINT=/path/to/dofa-weights.pth
export OUTPUT_ROOT=/path/to/run-output
export CACHE_ROOT=/path/to/cache
export CHECKPOINT_ROOT=/path/to/checkpoints
```

Read [DATA_AVAILABILITY.md](DATA_AVAILABILITY.md) for source links and data access conditions. Do not place downloaded data, model weights, or generated artifacts in the source tree.

## Training workflow

### Stage 1 distributed training

Prepare the BigEarthNet-S2 and WHU-Hi manifests first. Then run Stage 1A followed by Stage 1B using `torchrun`:

```bash
WORLD_SIZE=3 bash launch/stage1.sh
```

The launcher writes each phase under `$OUTPUT_ROOT/stage1`. Stage 1B initializes from the Phase-A checkpoint.

### Stage 2A training

The Query-Former adaptation worker accepts explicit local paths and can be launched independently per seed and GPU:

```bash
bash launch/stage2a_worker.sh 20260802 0
bash launch/stage2a_worker.sh 20260803 1
bash launch/stage2a_worker.sh 20260804 2
```

Set `STAGE1_CHECKPOINT` before launching. The worker builds or reuses a visual-feature cache tied to the source annotation and checkpoint fingerprints.

### Stage 2B modality adaptation

Create its metadata cache from a prepared Stage-2A cache:

```bash
PYTHONPATH=. python scripts/prepare_stage2b.py \
  --stage2a-cache "$CACHE_ROOT/stage2a.pt" \
  --expected-stage2a-cache-sha256 "$STAGE2A_CACHE_SHA256" \
  --cddm-root "$DATA_ROOT/CDDM" \
  --plant-root "$DATA_ROOT/PlantExpertVQA" \
  --output "$CACHE_ROOT/stage2b_metadata.pt" \
  --report "$CACHE_ROOT/stage2b_metadata.json"
```

Run `scripts/train_stage2b.py` once for each arm and seed. The entry point takes the Stage-1/Stage-2A checkpoints, metadata cache, DOFA and Qwen locations, and optimizer settings as command-line arguments. Independent workers can run concurrently on separate GPUs.

### Sparse residual experts

Prepare a Stage-2 training cache and run the MoE trainer:

```bash
PYTHONPATH=. python scripts/train_moe.py \
  --config configs/model.json \
  --cache "$CACHE_ROOT/moe_train.pt" \
  --vocabulary configs/concepts/agriculture.json \
  --output "$OUTPUT_ROOT/moe" \
  --epochs 4 --accumulation 128
```

The router operates on decoder token hidden states. The four experts are low-rank residual adapters added to the always-active dense feed-forward path.

### LoRA continuation recipes

The data-expansion and 25:75 data-balance recipes both start from the same MoE checkpoint. They do not start from each other. The checkpoint must be a full model state created by `scripts/train_moe.py`. Build the required cached training records and optional label-derived semantic alignment targets using the supplied dataset adapters, then run either recipe:

```bash
PYTHONPATH=. python scripts/prepare_semantic_targets.py \
  --cache "$CACHE_ROOT/lora_train.pt" \
  --qwen-model "$MODEL_ROOT/Qwen2.5-3B-Instruct" \
  --output "$CACHE_ROOT/semantic_targets.pt"

PYTHONPATH=. python scripts/train_stage2c.py \
  --parent "$CHECKPOINT_ROOT/moe/checkpoint_last.pt" \
  --cache "$CACHE_ROOT/lora_train.pt" \
  --config configs/stage2/expansion.json \
  --semantic-targets "$CACHE_ROOT/semantic_targets.pt" \
  --output "$OUTPUT_ROOT/lora_expansion"

PYTHONPATH=. python scripts/train_stage2d.py \
  --parent "$CHECKPOINT_ROOT/moe/checkpoint_last.pt" \
  --cache "$CACHE_ROOT/lora_train.pt" \
  --config configs/stage2/balance.json \
  --semantic-targets "$CACHE_ROOT/semantic_targets.pt" \
  --output "$OUTPUT_ROOT/lora_balance"
```

Each worker writes periodic resumable checkpoints and a local loss trace. To resume an interrupted run, pass `--resume` with its existing output directory. Keep checkpoints and generated traces outside the repository.

### Comparison model setup

`configs/comparison` contains model identifiers and fine-tuning setup templates for Qwen2.5-VL, LLaVA-1.5, and RSGPT. Download each model and its auxiliary vision components from the upstream maintainers and follow their separate licenses.

## Validation

```bash
PYTHONPATH=. python -m compileall -q agrimoe scripts tests
PYTHONPATH=. pytest
```

The Apache-2.0 license in this repository covers the source code only. It does not grant rights to the datasets, DOFA, language models, or comparison-model components.

## Checkpoint hand-off

Set checkpoint paths explicitly when moving between entry points.

| Entry point | Saved checkpoint | Initialization |
| --- | --- | --- |
| Stage 1A | `$OUTPUT_ROOT/stage1/phase_a/checkpoint_best.pt` | Pretrained DOFA |
| Stage 1B | `$OUTPUT_ROOT/stage1/phase_b/checkpoint_best.pt` | Stage 1A through `--initial-weights` |
| Stage 2A | `<output>/<query_mode>/checkpoint_trainable.pt` | Stage-1 visual cache and local Qwen |
| Stage 2B | `<output>/checkpoint_trainable.pt` | Stage 2A through `--stage2a-checkpoint` |
| MoE training | `<output>/checkpoint_last.pt` | Model configuration and pretrained Qwen |
| Expansion LoRA | `<output>/checkpoint_last.pt` | Complete parent through `--parent` |
| Balanced LoRA | `<output>/checkpoint_last.pt` | Same parent as expansion through `--parent` |

The four Stage-2 entry points are A, B, C (expansion), and D (balance). C and D use alternative source schedules from the same parent. The simplified MoE entry point constructs a fresh bridge and experts. Historical intermediate adaptation and delta-checkpoint consolidation are not automated by this release. The supplied model configuration matches the final checkpoint tensor layout, while the public runners are a cleaned implementation and have not been used to rerun the complete historical training sequence.
