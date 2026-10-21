# Real-checkpoint contract diagnostic: bounded results and audit deviation

## Run and audit status must not be conflated

- Runtime source `94deaab`, controller `f943c3c`, config SHA
  `e4b1fbe190f48a56800100bea1be61fe235e4a612887491ab6d1bda1326e2fa6`.
- First new-campaign slot:7200s reserved; actual launcher wall174.133s,
  peak Torch reserved6308MiB, worker exit0. All3 whole-model fingerprints unchanged.
- Actual36 Stage2,36 generations/180generation LM calls,180uncached replay LM calls.
  Zero optimizer updates/backwards. All evidence sealed before analysis.
- **Original CPU audit FAILED** at fixed processor reconstruction. Preserve its
  failure receipt; no prospective-audit success, promotion or SOTA claim.

## Explicit post-hoc CPU supplement (no real-model rerun)

The pinned Qwen generation metadata has `repetition_penalty=1.05`. The original
CPU audit incorrectly reconstructed only first-token/min-length masks, omitting
that penalty. The actual original decoding was not changed by this diagnostic.
A separate supplementary auditor reproduces the penalty over generated history;
GPU/CPU float32 score arithmetic also differs at about1e-6, so the supplement
checks exact finite masks and greedy choices plus score tolerance
2e-6+2e-7|score|. This score tolerance is a disclosed post-hoc amendment, **not**
a relaxation of the registered BF16 raw-logit agreement threshold.

Supplement status `POSTHOC_CPU_SUPPLEMENT_VALIDATED`, prospective_audit_pass=false.
It rechecks seals/registration/receipts/counts/state reports and raw-logit errors;
all data remain private. Original failed auditor and failure record are retained.
Supplement CPU tests use the actual Transformers repetition processor and reject
nonfinite logits, excess work, non-greedy IDs and changed scores. This is CPU
arithmetic verification, not an independent replay of the complete base weights.

## Scientific observations

| Arm | Checked positions | Raw top1 matches | Positions within registered tolerance | Maximum raw logit absolute error |
|---|---:|---:|---:|---:|
| Parent |60|60|12|0.500000|
| Control |60|60|12|0.500000|
| Candidate |60|60|12|0.4140625|

All36 teacher-packing prefixes exactly equal generation prefill embeddings/masks,
with ignored prefix labels. Only36/180 positions satisfy the original
.125+.01|teacher| per-logit tolerance; **do not claim full cache/logit agreement**.
All180 raw argmaxes agree, but this does not make the numeric discrepancy disappear.

For each arm, correct versus zero/wrong changes first-position raw logits:
max-absolute differences range1.49–7.32(parent),1.09–5.95(control),
1.16–6.63(candidate). Nevertheless all matched condition contrasts have identical
generated sequences. This argues against a literally disconnected visual input
for these examples, not proof of useful image grounding or accurate answers.
No reference-based new performance score was used.

Scope is only four already consumed, parent-seen Train-derived probes, first2 per
source in original metadata order; not unseen Dev, independent confirmation or SOTA.

## Next discriminating hypothesis, not yet executed

Check the same real checkpoint under FP32 versus BF16 replay, retaining original
prompt/greedy settings, to distinguish numerical/shape effects from a persistent
implementation discrepancy before making architecture or training decisions.
A second unique registration/output/source freeze must precede any such run.

Do not attribute this run to expert-capacity token dropping: the recorded router
uses E4,K2,C2, so `ceil(C*T*K/E)=T`; each expert receives at mostT assignments and
none can be dropped by this cap. This source-level exclusion does not rule out
other routing/numerical differences. No dropless-capacity patch is warranted here.

New campaign has **1/4 slots reserved,7200/28800seconds**, with3 remaining. No
refund of unused reserved time; original8/8 campaign untouched. PR#9 remains Draft;
no full-CI bypass or automatic merge on these diagnostic findings.
