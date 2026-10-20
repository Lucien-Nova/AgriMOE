# CPU visual-feature audit results

Fixed cached-visual mean features, per-source Train-only standardization/L2 and cosine
class centroids. Same pinned Train-derived pack: 64 Train/16 probe; not independent or
unseen to parent. No pretrained model/raw image/GPU/Dev/Test/Native access.

| Source | Probe correct | Probe accuracy | Train LOO correct | LOO accuracy | Majority/chance |
|---|---:|---:|---:|---:|---:|
| cddm | 6/8 | 0.7500 | 19/32 | 0.5938 | 0.1250 |
| plantexpertvqa | 3/8 | 0.3750 | 15/32 | 0.4688 | 0.1250 |

## Interpretation

- Mean visual inputs are not completely uninformative under this crop diagnostic, especially CDDM.
- Do not infer encoder adequacy, independent generalization or LLM grounding from eight probes/source.
- This source-known stratified classifier is not an annotation-conditioned VLM inference policy.
- Other spatial/token structure is not tested by a mean-vector probe; low accuracy does not prove encoder failure.
- Larger training/unchanged evaluators and independent confirmation are still required for SOTA.

## Integrity/resource record

- Source `a461b0cdbcca8d2de02f4bc14bacc9ef2ed3ffab`, controller `bffac5c732b5969e6bd80b1b5f60add28ca43e59`.
- All80 preregistered rows, identities/groups/exact visual hashes, 256D/RGB/finite inputs and literal labels verified; no row replacement or filtering after scores.
- Probe never enters standardization/fit/predict targets; LOO refits on other31 Train per fold.
- Private features/labels and predictions sealed before aggregation; arithmetic/hash consistency checked. This is not a separately implemented classifier audit.
- 3.896s wall, single CPU thread, CUDA uninitialized, GPU model forwards0, neural updates0. Classical centroids were fitted on Train.
- Conservatively consumes one original1800s reservation: 5/8 slots used, 3 remain; no new ledger/refund/retry.
- Raw row data remain local; only these aggregates and evidence hashes are published.
- PR #7 remains Draft; necessary historical full-CI failures are not bypassed.
