# Critical correction: Train target sentinel replacement

## Invalidated interpretation

The frozen decoder-LoRA v1 (aad57ad) and semantic-alignment v1 (c37a377)
runners call `collator(crop.base.blind([sample]))` for training. The historical
`diagnose_agrimoe_crop_signal_v1.blind` explicitly replaces answers with
`__INFERENCE_ONLY__`; their `full_answer_loss` consumes `batch.answers`.
Thus the claimed original full-answer supervised objective was **not executed**.
The observed loss decrease cannot establish crop learning, overfitting of actual
crop answers, or a valid LoRA/objective-factor comparison. Prior numerical F1/EM
summaries remain descriptive outputs of wrongly trained checkpoints, not valid
scientific evidence against either architecture/training hypothesis.

LoRA v1 originally CPU_AUDIT_PASS: seals, step counts, frozen weights and reference
scoring were checked, but original Train-answer identity was not. That important
coverage gap is now explicit. Existing raw artifacts, audits and committed reports
are retained unchanged; this corrigendum supersedes their training interpretation.
The semantic worker was terminated immediately after finding the defect, before
any joint final prediction seal or scoring; no valid result metrics are available.
Its private partial control checkpoint is not promoted or evaluated after failure.

## Scope and non-claims

The earlier mean-residual runner independently supplies original `(sample.answer,)`
to `_language_inputs` in its teacher path, not the sentinel batch answer; it is not
invalidated by this same defect. Generation/cache and BF16/FP32 diagnostics did not
train and their bounded numerical observations are not invalidated by this finding.
No claim that this is the only cause of weak grounding. No Test/Native inspection.

## Resource accounting and decision

Slot4 terminal receipt:617.186631s, own workerSIGTERM(-15),launcher failed; planned
partial forward/update totals are not reported as completed actual work.
All four launched reservations charge7200s each:4/4,28800/28800s,zero refunds/retries.
Actual sum of launcher elapsed receipts2058.296499s, not GPU kernel-active time.
Campaign execution is closed. Old campaign remains immutable. No new GPU run is
allowed without a new explicit resource envelope. PR#11/#12 remainDraft/unmerged;
no trained candidate promoted or SOTA claimed. Isolated portable tests at c37a377
4650passed/6skipped/52historicaldeselected did not catch missing integration target
checks; complete required CI remains failed, not bypassed.

## Minimal next correction

Keep inference-only sanitization separate from supervised training collation.
Use original-answer-preserving `sanitize_sample` on original samples exactly once,
assert original answer/sample identity and zero concept masks/values after collation,
and assert actual nonignored causal labels equal original tokenizer IDs+EOS before
LM forward. Save private target receipts for independent CPU reconstruction from
the pinned pack/tokenizer. Reject sentinel answers and changed/truncated targets
outside the registered packing contract. Add an integration regression exercising
the actual historical blind function, not only hand-built synthetic batches.
A versioned replacement runner must remain disabled until new budget authorization;
passing CPU checks does not repair or validate completed invalid training retroactively.
