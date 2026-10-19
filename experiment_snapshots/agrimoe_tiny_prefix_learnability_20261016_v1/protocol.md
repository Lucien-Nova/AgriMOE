# Tiny prefix learnability versus image connector — 2026-10-16

## Objective and boundaries
Test whether the frozen language decoder can be steered to crop words using its existing visual-prefix interface, and separately whether the existing image connector can learn those correspondences on an extreme-small Train subset. These are mechanistic overfit diagnostics, not independent confirmation or evidence of SOTA. Per-sample optimized prefixes explicitly use Train supervision and are NOT an image-understanding model or a deployable candidate.

Reuse the sealed source pack from plant_answer_margin_20261015_v1 and the original parent bank bound by connector_crop_alignment_20261016_v1. Select only from its64Train: for each source, take the first2 literal entities in sorted order, then the min sha256(seed20261016,sample_id) donor per entity. Total4 unique Train images,2different labels/source. Freeze IDs before any model forward. Use all8 original, unchanged candidate answers/source from crop_signal_v2. Do not select classes, images, answers or hyperparameters based on scores. No old16probe, Dev/Test, or Native reference reads/forwards.

## Two interventions
1. direct_prefix: freeze the entire model. Initialize4 independently optimized prefix tensors from the actual parent image prefixes; preserve original valid masks and shapes. Fresh AdamW LR.01, WD0. Only these external prefix tensors update. At evaluation, correct/zero/wrong mean own optimized prefix / zero prefix / other sample's prefix within the same source. This tests interface learnability, not dependence on an image encoder.
2. connector: restore identical parent, freeze language/LoRA/MoE, activate only existing bridge role (no new module). Fresh AdamW LR1e-4, WD.01. Correct/zero/wrong are original / zero / other sample's input visual features within source; recompute prefixes through the connector. These controls are NOT identical to direct_prefix controls and are reported separately.

Both optimize causal crop-token CE from original Train answers only: no template/EOS loss, auxiliary weight0. Fixed32 updates/arm, microbatch2, accumulation2, effective batch4,128exposures/arm (32 repetitions of4fixed images). Seed20261016, AdamW betas(.9,.999), eps1e-8, clip1, BF16, model eval with autograd enabled, router noise0, capacity2, gradient checkpointing disabled. Fixed final32 checkpoint; no best-step picking, extra smoke updates, automatic retries, budget extensions or learning-rate search.

## Measurements, budgets and integrity
Before AND after each arm: all4Train ×3conditions ×8candidate scoring, plus free generation(max96,min2). Total384 candidate teacher-forced samples,48candidate-prefix samples,48fresh generations. Training256teacher-forced samples,128backward calls,64optimizer updates. Initial prefix extraction4stage2 samples once; stage2 sample-forward upper bound356=4+256+48+48. Teacher-forcing and generation are operations, not independent examples.

Validate answer token contracts and all prefix/mask/donor shape compatibility before the first optimization forward. First real backward must show finite nonzero prefix gradient and no language/MoE gradients; no separate smoke update. Audit full-model frozen state fingerprints per arm; direct_prefix entire model unchanged, connector all nonbridge state unchanged. Check active parameters actually change and all losses/gradients/weights finite. Record exact sample exposure order. Seal raw candidate traces, raw generations, histories, checkpoints and audits BEFORE computing summaries. Record dynamic progress safely without changing frozen code.

## Preregistered decision
Per arm diagnostic pass requires final correct crop rank>=.75, correct-minus-zero>=.25, correct-minus-wrong>=.25, finite values, nonzero active update, frozen invariants and exact budgets. With4samples, this is only a learnability check, no statistical or generalization claim. Report source-wise rank, free EM/F1 and target crop NLL including any deterioration.

- direct passes / connector fails: decoder-prefix interface can be optimized under this intervention; prioritize connector mapping/optimization, not blind data scaling.
- direct fails: no proof of interface impossibility, but do not expand data; review input contract, decoder adaptation limitations and this finite optimization budget.
- connector passes: only allows separately registered larger balanced Train + image-disjoint unupdated validation with correct/zero/wrong controls. Does not automatically authorize SFT, promotion or a SOTA claim.
- Any failure: record and stop this registration; do not overwrite old artifacts or retry automatically.

## Safety and reproducibility
Only explicitly authorized shared GPU0 UUID GPU-cda6fe81-63da-c256-362d-226bd355b6e1, >=24000MiB free at launch, CUDA allocator cap20GiB. It may already have compute applications; never signal other processes. Freeze local runner/tests/protocol/config, prior evidence, runtime scripts/agrimoe/tests and protected assets before run. No source/runtime edits after prepare. Existing formal three-seed Test, parent weights, Native400 and references remain untouched. Stage1 numerical re-encoding/cache equivalence remains untested and is not implied by this experiment.
