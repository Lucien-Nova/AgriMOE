# AgriMoE Train-only bridge prefix distillation / 20261016 v2

## Hypothesis and boundaries
A per-image free prefix succeeded on the frozen four-Train diagnostic, whereas
crop-token-CE bridge training did not establish visual dependence. Test whether
supervised bridge regression can reproduce that already sealed prefix. This is
NOT an independent validation or a paper main accuracy result. No Test, Native
references, data expansion, new SFT, architecture module, or promotion is allowed.
Stage1 re-encoding/cache numeric agreement remains unverified.

## Frozen evidence and pairing
Verify every artifact in the prior tiny-prefix evidence manifest, recursively
verify the prior registration, and preserve its exact four records and donors.
Use direct_prefix.pt final_prefix as frozen teacher, initial_prefix as fixed
per-sample normalization, and the sealed mask. Strictly compare the student's
before-prefix with initial_prefix at rtol=atol=1e-5 and require equal masks.
Recover the ORIGINAL parent small checkpoint, not the failed bridge checkpoint.
Questions are answer-blind and the cached text embedding is question-derived.

## Fixed training
Single bridge-only arm, seed 20261016, 32 updates, batch 4 = micro 2 x accum 2,
128 sample exposures. AdamW lr=1e-4, wd=.01, betas=(.9,.999), eps=1e-8,
clip=1. BF16 autocast, model eval with gradients, checkpointing disabled,
capacity=2, auxiliary loss=0. Language/LoRA/MoE remain frozen. Only existing
bridge parameters returned by activate_bridge can be optimized.

Loss = sample mean of masked MSE(student, teacher) / masked MSE(initial, teacher).
Each sample has its own denominator; baseline must exceed 1e-12. No answer CE,
LM forward, or generation during optimization. No new architecture or LR search.
First backward must have finite nonzero prefix gradient, no teacher gradient,
and no frozen model gradient. Record full frozen-state hashes before/after and
check the saved small bank against original parent tensors.

## Fixed evaluation and budget
Before and after: four actual prefixes, three visual controls (correct / zero /
wrong same-source other-species image), 8-candidate crop token likelihood and
fresh generation (max96/min2). Old tiny helper defines the frozen controls.
Budget: 32 updates, 64 backwards, 128 training Stage2 sample forwards,
8 measurement Stage2 forwards, 192 candidate teacher-forced sample forwards,
24 candidate-prefix sample forwards, 24 generations; upper Stage2 budget184.
No teacher-forced TRAIN forwards, old-probe forwards, auto-retry, or extra steps.
Fixed-final checkpoint only. Historical CE connector is hash-bound context,
not a newly rerun or independent matched replicate.

## Gates and disposition
Pass only if mean per-sample final relative MSE<=.5 AND correct crop ranking>=.75
AND correct-minus-zero>=.25 AND correct-minus-wrong>=.25, with finite states,
active changes, frozen invariance and exact budget all true. Even pass does not
promote or establish generalization. It only supports a separately registered
larger-Train + image-isolated validation. Failure ends this budget without retry.

## Operational safety and provenance
GPU0 user-authorized SHARING, fixed UUID, minimum free 24000MiB, allocator20GiB.
Never signal or change others' jobs. Resource guard before attempt. Freeze
runtime, configs, code, tests, protocol, audit and teacher inputs at prepare.
Seal all raw measurements/history/checkpoint/state before any metric summary.
Independent CPU audit verifies seals, recomputes metrics and prefix errors, and
emits evidence manifest. Protect formal three-seed aggregate and Native400 by
SHA256 checks. Do not read native confirmation references.

## v2 engineering correction
User authorized continuation after v1 failed before optimizer construction.
v1 retained unchanged; training updates/exposures were 0/0. Only two
tiny.evaluate invocations now explicitly supply prefix=None, mask=None.
The real helper signature must be bound for every invocation before prepare.
All scientific settings, teacher, samples, gates and budget are unchanged.
The prior failure audit is hash-bound to this registration.
