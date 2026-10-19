# GFM Adapter Validation

## Setup

- Checkpoint: `/home/remote/lichen/code/AgriMoE/Geospatial_Foundation_Models/output/simmim_pretrain/gfm.pth`
- Dataset: `/home/remote/lichen/code/AgriMoE/Geospatial_Foundation_Models/dataset/ucmerced`
- Split: official reconstructed UCMerced train/val (1260/420)
- Resize: 256 x 256 bicubic
- Normalization mean: (0.485, 0.456, 0.406)
- Normalization std: (0.229, 0.224, 0.225)
- Backbone: frozen GFM Swin-B, final pooled 1024-d feature
- Linear probe: AdamW, lr=0.01, weight_decay=0.0, epochs=200

## Feature Equivalence

| Split | Max absolute difference | Mean absolute difference | Mean cosine similarity |
|---|---:|---:|---:|
| Train | 0 | 0 | 1 |
| Val | 0 | 0 | 1 |

## Linear Probe

| Implementation | UCMerced validation Top-1 |
|---|---:|
| Native GFM backbone | 97.3810% |
| AgriMoE GFMBackboneAdapter | 97.3810% |
| Absolute metric difference | 0.000000 pp |

## Result

The adapter preserves the native GFM representation and passes Task 6.
