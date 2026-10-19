# Frozen formal comparison audit

Pure CPU scoring/statistics of frozen predictions; no new Test inference.

| Model | Micro Task Correct | Micro Token F1 | Macro-task Task Correct | Macro-task Token F1 |
|---|---:|---:|---:|---:|
| agrimoe_seed_20260911 | 0.087659 | 0.267850 | 0.134173 | 0.180601 |
| agrimoe_seed_20260912 | 0.019450 | 0.198068 | 0.063801 | 0.136663 |
| agrimoe_seed_20260913 | 0.020780 | 0.145259 | 0.053729 | 0.105946 |
| rsgpt_reproduction_track_b | 0.188908 | 0.461931 | 0.269944 | 0.320240 |
| geochat_7b | 0.201470 | 0.452746 | 0.275545 | 0.345413 |
| skysensegpt_7b | 0.206800 | 0.451630 | 0.288847 | 0.337390 |
| agrichat_7b | 0.241106 | 0.438753 | 0.318738 | 0.322669 |
| skyeyegpt | 0.114468 | 0.251803 | 0.135625 | 0.174467 |
| agrimoe_three_seed_mean | 0.042629 | 0.203726 | 0.083901 | 0.141070 |

Pending baselines: []

No SOTA claim. Bootstrap intervals are conditional on frozen checkpoints.
Three-seed mean is not best-seed selection; external training variance remains unknown.

Source: `outputs/agrimoe_formal_comparison_audit_20261010_v2/comparison_table.md`

SHA256: `702e2a801ab94081ca0b19acd5d7261e52b913b69784507a80a1daae7e0c82b8`
