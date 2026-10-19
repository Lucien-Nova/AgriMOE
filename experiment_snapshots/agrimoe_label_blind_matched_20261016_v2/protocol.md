# Fixed matched label-conditioning intervention

Diagnostic only: four previously selected Train samples, not held-out validation.
Question formatting, answers, images, initial parent bank and seed are identical.
Only gt_conditioned training may consume true concept values/masks; label_blind
uses the prepared LabelBlindCollator. Answers remain language supervision.
This is a matched causal control of the conditioning discrepancy, not the first
blind bridge experiment: earlier tiny CE and distillation were already blind.

Each arm: bridge-only, frozen LM/LoRA/MoE, 32 AdamW updates, batch 2 x accumulation
2, 128 exposures, lr 1e-4, wd .01, clip 1. Existing sample-balanced crop-token CE
is retained to avoid adding another objective change. This is NOT broad SFT.
Model eval-with-grad, router noise zero, capacity 2, auxiliary concept loss zero.
Reset full small bank, gradients, optimizer, seed before second arm.

One shared before and two after evaluations: always blind to concept labels;
correct, zero visual-token input (not necessarily zero decoder prefix), wrong
same-source image. 36 fresh generations, 288 candidate LM sample forwards,
36 candidate prefix forwards, 256 training LM sample forwards, 64 updates total.
Rank over eight pre-existing within-source candidate answers is not free EM.
Raw scores, generations, histories, checkpoints and state audits sealed before
summary. Train answers are intentionally used in training and later scoring;
this seal does not constitute an unseen-label evaluation.

Gate: crop accuracy >= .75 and improved from parent; correct-minus-zero and
correct-minus-wrong both >= .25; free F1 no worse; finite/changed active state,
frozen invariant and exact budget. Even gate pass is diagnostic, never promotion.
A label-repair benefit additionally requires improvement over the matched GT
arm in correct crop accuracy with both visual gaps nondecreasing; otherwise no
claim of validated performance repair. No retry or budget extension on failure.
GPU0 user-authorized shared UUID, >=24000 MiB free, allocator cap20 GiB.
Formal Test and Native references are never used; protected hashes stay bound.

## v2 authorization and engineering-only change
User explicitly authorized a fresh GPU attempt after the failed v1. GPU0 was
observed idle with no compute processes. v1 stopped before any model forward or
training update. v2 changes only the nonconcept wavelength metadata equality
check to recognize identical NaN missing sentinels and check shape/dtype.
All model, data, objective, budgets and no-automatic-retry rules are unchanged.
v1 failure evidence is bound in config. No failed frozen file is edited.
