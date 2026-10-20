# Train64 identity-initialized mean-visual residual pilot

## Prospective hypothesis, not another four-row search

The registered CPU feature audit found crop information in mean cached visual input
(CDDM6/8 probe, PlantExpert3/8, chance1/8), while the four-row LLM objectives/policy
variants failed their gates. This motivates a direct, trainable image-mean residual
alongside the useful existing prefix, not removal/freezing of the learned projection.

Both arms install the identical zero-initialized `CachedVisualPrefixResidual`:
non-affine LayerNorm256 -> bias-free Linear256x2048, broadcast to valid prefix slots
with inverse sqrt(valid-count) scaling. Control freezes this new zero matrix; candidate
trains it along with the same original bridge. Initial outputs/sequence lengths and
common weights match the parent. There are no new slots or answer-derived conditions.
Raw-zero visual input remains zero in this added path even after training; the rest
of the bridge can still change and no whole-model text-only claim follows.

An explicit opt-in installer augments the model instance Stage2 output with its masked
raw visual mean. Shared/hash-frozen bridge and Stage2 source bytes are unchanged. The
installer-bound `_prepare_visual_queries` path
is used in training and generation; no train-only workaround. Counter observes actual
Qwen base model underneath PEFT, since generation can bypass PEFT's outer forward.
New model parameters/backward work differ; no FLOP/parameter matching claim.

## Data, optimizer and final-state rule

Exact previously approved hash-bound pack:64 Train/16 Train-derived probe, with
source/entity balanced frozen original Train order. IDs/groups/hashes/RGB/finite values
are checked using the completed input-audit contract. Probe is **not parent-unseen or
independent** and cannot establish SOTA/generalization. No new Dev/Test/Native/raw
image/prediction reference file is opened.

Each arm: one pass64,16 updates, micro1 x accumulation4, fresh AdamW at arm start with
persistent state within arm; LR1e-5, WD.01, betas(.9,.999), eps1e-8, clip1, eval-with-grad,
BF16, capacity2/noise0/aux0 and no language checkpointing. Both arms reset the exact
same small parent plus zero residual. Fixed final16 checkpoint, no metric-based early
stop, checkpoint/seed selection or expansion. Persistent step/reset/whitelist/finite/
unused/frozen-object version checks each update; full frozen state_dict fingerprint
before/after each arm. CPU auditor checks small checkpoints and optimizer step traces;
full base invariance remains runtime-only, no GPU replay claim.

Loss is sample-balanced **full answer CE including EOS**, not crop-only CE or the
rejected paired loss. Ground truth is supervised target only; original sanitize/blind
input contract clears concept labels, uses placeholder input answers, then manually
packs real targets for teacher forcing. Same preprocessing for generation; no probe
answer is passed into model generation.

## Fixed evaluation and request budget

Initial parent sentinel: same old four Train correct/replay/zero/wrong/no-prefix,
20 Stage2/40 LM sample forwards, sealed before baseline arithmetic/optimizer. Parent
crop CE must replay the previous reference within atol=rtol1e-5.

Parent correct generation16; then each final arm: teacher NLL16x4 conditions and
native greedy generations16x3 (correct/zero/wrong). Fixed max96/min2, no sampling,
batch1, original generation repair/processor/prompt/decoder settings. Seven generation
groups total112. Raw outputs from all groups and fixed references are jointly sealed
before any F1/EM computation. Teacher losses never select an update/checkpoint.

Exact budget:32 optimizer updates,128 backwards;388 Stage2 sample forwards and296
teacher LM sample forwards (including training and sentinel),112 generations,
<=10752 generation LM sample calls (<=96 per request). Max actual LM calls11048.
Request trace has378 entries with exact phase/order/source position; gradient/prefix
mode and batch/count bounds checked before forward. Source freeze and20GiB allocator
checked; inherited campaign lock/single worker/process-group watchdog<=1800s, no retry.
Shared original ledger, no extra GPU/paid/network resource and no foreign-process signals.

## Prospective pilot gate and limits

Frozen existing answer-token F1/normalized EM semantics, micro and source-macro F1,
source-level protection. Candidate must gain >=.02 macro F1 over both control/parent,
EM not lower, neither source drop >.02 against either, and correct F1 exceed each
zero/wrong condition by >=.02. Partial improvements fail. No posthoc thresholds, lucky
checkpoint or control promotion. The16 parent-seen probes are an exploratory pilot,
not an official benchmark, confidence interval or independent confirmation.

Even pass only motivates a properly registered full Train/Development/multiseed study.
Required historical full-CI failures are not bypassed; no main merge, SOTA claim or
formal model replacement is authorized by this pilot. Weights/optimizer states/raw
outputs/labels/traces remain local; publish reviewed aggregate metrics and hashes only.

Default config disabled; actual execution must separately freeze source/config/plan,
record user-standing authority and select a freshly checked approved GPU UUID.

## Synthetic CPU checks

Identity-at-init, padding invariance and zero-input residual; shared real bridge API;
persistent AdamW versus reference over multiple steps; reset/whitelist/frozen mutation/
nonfinite/micro-budget refusals; underlying-base generation count/cap; independent
F1/EM/pilot arithmetic; full mocked CPU worker->training->generation->seal->audit.
No pretrained/GPU integration score is implied by these tests.

The first isolated test revealed two historical reconstruction guards requiring the
shared bridge's exact original bytes. The design was corrected, not the guards: both
shared bridge and Stage2 core edits were withdrawn; only the explicit per-instance
installer activates the new path. Frozen hashes/assertions remain unchanged.

Final isolated source-only portable regression: **4,613 passed /6 pre-existing skips /
52 explicitly historical deselections**, exit0,158.59s. Supplemental Python open-event
guard observed zero original-server-directory opens (not an OS/subprocess sandbox).
Existing GFM environment, not a fresh dependency installation. Shared frozen bridge/
Stage2 core source remains unchanged; all behavior is opt-in. GPU outcome untested at
this implementation checkpoint and must be reported separately, never inferred from
the synthetic end-to-end flow. Required full historical audits remain unresolved.

## First real v1 attempt failed before model/data access

The real launcher wrote `controller_plan_sha256`, while the worker requested
`plan_sha256`. v1 stopped in0.326s at this guard before asset verification/model load.
No neural forward/update or valid metrics; this is an implementation failure, not
evidence against the architecture. Its output/config/receipt stay immutable and one
full slot remains charged (6/8,2 left), no refund or same-ID retry.

The field is corrected to the canonical launcher spelling. The CPU orchestration
test now invokes the actual launcher rather than hand-writing provenance and checks
worker->training->generation->seal->independent audit. Related regression:30 passed.
Any subsequent attempt needs a new reviewed committed registration/source hash and
consumes another slot; no automatic resubmission of failed v1.

## v2 initial sentinel accounting failure and reviewed counter correction

v2 loaded real weights and failed in37.827s during the initial sentinel, before any
optimizer. Base-only hooks missed teacher calls because PEFT can delegate through
`base.forward` directly. No complete observed call trace or valid performance metric
was produced; do not report this as zero model execution or candidate degradation.
The slot remains charged (7/8,1 left), old evidence/config never overwritten.

A real random tiny Qwen2+PEFT CPU regression reproduced the failure before correction.
Teacher outer entry and base generation entry are now both observed with nested-depth
suppression (not simple double counting). Tests cover real teacher/generation, direct
forward delegation, nested calls, cap refusal and cleanup. Partial request counts are
written on failure with no raw inputs. Related checks:34 passed, no new GPU use.

Any final v3 attempt must have a new reviewed committed registration/source and count
the last original slot; no old-ID retry or budget enlargement. No SOTA/model claim.
