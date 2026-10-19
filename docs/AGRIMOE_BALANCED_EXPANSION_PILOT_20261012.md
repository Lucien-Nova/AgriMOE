# AgriMoE balanced expansion pilot

## Scope

This is a Development-only data-mixture screening experiment, not a replacement
for the completed three-seed formal AgriMoE Test and not a SOTA claim.
The two arms share the formal seed-20260911 epoch-1 parent and fresh AdamW.
Each arm uses 4,096 exposures and 32 global optimizer updates, global batch 128,
with GPU1/GPU5 DDP (micro-batch 2 per rank, accumulation 32).

## Training verified complete

| Arm | Updates | Exposures | Mean training loss over updates | Last batch loss | Maximum preclip gradient norm |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original CDDM/Plant mix | 32 | 4096 | 1.771970 | 1.563106 | 20.299212 |
| Balanced six-source mix | 32 | 4096 | 2.175382 | 1.402979 | 300.109772 |

Both arms clipped gradients in all 32 updates. Rank-0/rank-1 loss records agree;
the first and last update parameter fingerprints agree across ranks.
Last-batch losses are not an effectiveness comparison: mixtures and batch
contents differ, and the total objective includes language and auxiliary terms.

Training artifacts: `outputs/agrimoe_balanced_expansion_pilot_20261012_v1`.
The data pack has 4,096 unique visual groups within each arm.
Original mix: CDDM 2048, PlantExpertVQA 2048.
Expanded mix: CDDM 768, PlantExpertVQA 768, Agriculture-Vision 768,
BigEarthNet-S2 768, SICKLE 624, WHU-Hi 400.

## Compatibility and engineering caveats

The formal parent has only six task IDs. The expanded arm initially failed
before any optimizer update on out-of-vocabulary task IDs. A separate registered
amendment masks unsupported task IDs as missing instead of aliasing them to an
old task, while preserving images, questions and answers. This applies to 2,176
expanded training samples. No model tensor topology was expanded. Consequently
this experiment cannot establish task-ID specialization on the new tasks.

An earlier engineering startup executed one control update (128 exposures),
then failed in scalar-tensor fingerprint serialization. It is archived separately,
not used for model selection, and contributes 128 extra engineering exposures.
The accepted two-arm training budget is 8,192 exposures; total engineering plus
accepted exposures is 8,320. The completed control was not rerun when the
expanded arm resumed.

The original science JSON contains a future nominal timestamp relative to its
filesystem creation; it remains immutable. Actual execution times are recorded
in execution and data audits. No outcomes preceded creation of the data contract.

## Development decision contract

Use the existing deterministic broad Development selector: seed 20260920,
four samples per dataset/task/answer-mode stratum, 104 samples expected.
Primary metric is **macro dataset-task Token F1 for every answer mode**.
The legacy mode-aware metric (generation Token F1, otherwise task correctness)
is secondary only. Bootstrap 2000 paired resamples, seed 20261013.

All continuation conditions must pass:

- Primary improvement at least 0.02 over control.
- Paired 95% bootstrap CI lower bound strictly above zero.
- Neither CDDM nor PlantExpertVQA Token F1 decreases by more than 0.02.
- No evaluated answer mode Token F1 decreases by more than 0.03.

This is a small Development screening cohort, not independent Test evidence.
Do not append training or run Test automatically. Training completion alone does
not pass the gate. Evaluation state and results belong in the independent
`outputs/agrimoe_balanced_expansion_development_20261012_v1` directory.

## Completed Development result

Both arms generated and scored all 104 identical Development samples.
Ordered cohort ID SHA256:
`c33eece9699da4f48432c26169d2b760970afd79534c55c7b7a472ad0f715921`.
The paired statistics and gate were independently recomputed from frozen rows.

| Arm | Primary macro dataset-task Token F1 | Secondary mode-aware metric |
| --- | ---: | ---: |
| Original mix | 0.262840 | 0.246408 |
| Balanced expansion | 0.186278 | 0.177961 |

Primary difference: **-0.076562**. Paired 95% CI:
**[-0.114764, -0.042282]**; two-sided bootstrap p = **0.0009995**.
All four continuation conditions failed. Do not append fullscale training,
promote this checkpoint, or run a new formal Test for this candidate.

Dataset Token F1 differences (expanded minus control):

| Dataset | Difference |
| --- | ---: |
| AgroInstruct | -0.002753 |
| BigEarthNet-S2 | -0.054634 |
| CDDM | -0.120486 |
| EarthVQA | -0.133929 |
| PlantExpertVQA | -0.030528 |
| SICKLE | 0.000000 |
| WHU-Hi-HongHu | -0.225000 |

Answer-mode differences: generation -0.053560, short -0.098691,
choice -0.125000, numeric 0.000000, numeric_range -0.375000.
Some task-level cells contain only four samples; avoid population-wide causal
claims from these breakdowns. The screening cohort has no Agriculture-Vision
task, so it does not measure direct improvement on that new training source.

This rejects the **current equal-budget six-source mixture and compatibility
contract**, not the general hypothesis that more high-quality training data can
help. The original-task replay budget also fell from 4,096 to 1,536 exposures,
and unsupported task IDs were masked. These factors are confounded with the
mixture change; the failure cannot establish which one caused the regression.

Result SHA256:
`aaffe9648525e824269aca2b9c107d0f114ed10277df80df807c6cf625be114a`.
Report SHA256:
`cbbfebd849a1161c2ee0bf4924fec7b123b14e00a58698b5c524d479eef596f2`.
The completed formal Test aggregate and native 400-prediction file retain their
original hashes. Data-pack, training and evaluation regression tests: 27 passed.
