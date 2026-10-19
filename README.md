# AgriMoE

AgriMoE is an independent research codebase for agricultural multimodal representation
learning, semantic Query-Former training, and semantic-conditioned mixture-of-experts models.

The first implementation milestone exposes the pretrained GFM Swin backbone through a stable
adapter without modifying the upstream GFM repository or using its classification head.

## Development setup

```bash
conda activate GFM
pip install -e ".[dev]"
pytest
python scripts/smoke_test_gfm_adapter.py \
  --checkpoint ../Geospatial_Foundation_Models/output/simmim_pretrain/gfm.pth \
  --gfm-source-root ../Geospatial_Foundation_Models
```

## Stage 2 development

Stage 2 currently provides the fixed Query-Former baseline, task/concept/text dynamic queries,
versioned semantic fields, Stage 1 encoder transfer, attention export, and a synthetic trainer
used to validate the interfaces before real VQA datasets are connected.

```bash
python scripts/train_stage2.py \
  --query-mode full \
  --concept-vocabulary configs/concepts/agriculture_v1.json \
  --output-dir outputs/stage2_full_smoke

python scripts/visualize_query_attention.py \
  --snapshot outputs/stage2_full_smoke/attention_epoch_004.pt \
  --output-dir outputs/stage2_full_smoke/attention_export
```

Place the upcoming datasets outside the Python package so raw data is never mixed with source
code. The planned roots are `../datasets/cddm/` and `../datasets/plant_expert_vqa/`; dataset-specific
adapters and audited manifests will be added after their actual archive structures are inspected.

## Bounded autoresearch

Agent workflow setup is documented in [docs/AUTORESEARCH.md](docs/AUTORESEARCH.md).
The controller lives in the separate sibling `../autoresearch/` repository.
Read [AGENTS.md](AGENTS.md) before editing this target project.
The initial setup is CPU-only and does not launch training or grant GPU access.

## Attribution

This project uses a runtime adapter for components from
`boranhan/Geospatial_Foundation_Models`, which is based on Microsoft SimMIM. The upstream
repository remains separate and retains its original Apache-2.0 license and notices.
