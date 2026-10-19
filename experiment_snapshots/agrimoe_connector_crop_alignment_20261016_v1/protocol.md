# Connector crop lexical alignment intervention — 2026-10-16

## Scope and hypothesis
Train-only localization intervention, not a promoted model, SOTA claim, independent confirmation or full semantic-routing test. Reuse the exact sealed 64 Train / 16 Train-derived probe pack from plant_answer_margin_20261015_v1. Probe is excluded from these updates but may have been seen by the parent. No Dev/Test forward or Native references. Old formal results, checkpoints and predictions remain immutable.

Hypothesis: class information available in the visual prefix can be mapped to crop words by changing only the existing connector. Unlike the unsuccessful Oct13 connector-only whole-answer objective, optimize only causal crop-token CE in original, unmodified Train answers. No template/EOS loss, no auxiliary loss, no language/MoE updates. No new modules, no answer labels injected into model conditions. Existing token-only routing restoration stays unchanged.

## Fixed training contract
Parent: regularizer-fixed checkpoint bound by crop_signal_20261016_v2 registration. Existing bridge role only, all other parameters frozen and fingerprinted. Model eval mode with gradients enabled to suppress dropout/router stochasticity. Capacity factor 2.0 for train and eval. Seed20261016; fresh AdamW lr1e-4, betas(.9,.999), eps1e-8, weight_decay.01; clip1.0; BF16 autocast. Microbatch2, accumulation4, effective batch8; sequential traversal of all64 examples repeated8 times; 64 updates / 256 backward calls / 512 Train exposures. Fixed final checkpoint only, no best-step selection, no early-score-based extension, automatic retry=false.

## Measurements and budgets
Before and after: 64 Train correct-image 8-way candidate scoring; 16 probe each correct/zero/wrong-image 8-way candidate scoring and free generation (max96,min2). Candidates are deterministic original Train answer representatives from frozen crop_signal_v2, no score-based answer choice. 2*(64+3*16)*8=1792 candidate teacher-forced sample-forwards, 96 fresh generations total; 512 training teacher-forced sample-forwards. At most832 stage2 sample-forwards (512 train +224 candidate-prefix +96 generation); internal decoder/cache operations are not independent examples. No extra smoke training or retries. Preserve raw traces before summary, seal checkpoint, training history, frozen audit and measurements.

## Diagnostic gate (not promotion)
All required: final Train crop-word rank accuracy >=.75; correct-image probe crop rank improves >=.125 absolute vs same-run parent; final correct-image crop rank exceeds final zero and wrong-image ranks each >=.125; correct-image free EM does not decrease vs same-run parent. All losses/gradients finite, active parameters actually change, frozen parameters unchanged, budgets exact. Report per-source results even if aggregate passes. With16 probe this is mechanistic screening, not statistical generalization evidence.

If gate fails: stop; no style SFT, no automatic additional training, no checkpoint replacement. If gate passes: only permits separately registered visual-grounding validation and later multi-answer-form SFT, not immediate SFT or a SOTA claim.

## Resource/safety
Only explicitly authorized shared GPU0 UUID GPU-cda6fe81-63da-c256-362d-226bd355b6e1. Recheck >=24000MiB free immediately before loading; CUDA allocator cap20GiB. Do not terminate/signal any other process. Freeze registration, local runner/tests/protocol and existing scripts/agrimoe/tests runtime hashes before any forward. No runtime edits after prepare. Any failure is recorded and stops this registration.
