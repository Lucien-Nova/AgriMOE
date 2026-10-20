# AgriMoE autonomous research campaign — 2026-10-20

## Authority and current execution state

The user authorized autonomous research, including module/model-architecture changes,
losses, training strategies and hyperparameters, with PR-based delivery and conditional
merging. This is a standing code/research mandate, not a promise of SOTA and not an
unlimited GPU/data authorization. Current GPU execution remains disabled until a bounded
resource envelope is explicitly confirmed. Prior v2/v3 registrations remain immutable.

The controller entry remains `../autoresearch/program.md`; its new campaign draft is
`../autoresearch/plans/research_campaign_20261020_v1.json`. The controller is a separate
local repository; do not push its customizations to Karpathy's upstream origin.

## Evidence and immediate hypothesis

- The v3 one-step diagnostic supports learning-rate sensitivity on four repeatedly
  consumed Train examples. It does not demonstrate sustained learning or generalization.
- Correct-image crop CE remained higher than zero-visual CE for the lower-LR candidate.
  This does not identify a unique root cause or establish that visual processing is absent.
- `QwenVisionLanguageBridge.visual_to_language` has an affine projection. Zero query
  embeddings can still produce nonzero prefixes through its bias, while upstream learned
  queries/conditioning can also remain active. Thus zero input is not a text-only decoder.
- The existing `without_visual_prefix()` context removes visual/predicted-entity prefix
  slots while keeping the Stage2 computation. Any decoder-side visual adapters require
  separate inspection/disablement before claiming the entire model is text-only.
- CPU tests establish this interface distinction and exception/nesting restoration only;
  they do not establish the actual source of the historical score differences.

First research question: distinguish image-information utility, prefix effects and update
instability before selecting an architecture. Do not mechanically repeat failed paired
loss or connector-only recipes, or infer a full semantic-MoE result from a branch whose
semantic routing scales were disabled.

## Sequence, with evidence-dependent transitions

1. Inspect actual parent/runner contracts and the image-to-logit path using source and
   synthetic CPU tests. Verify train supervision does not enter inference inputs.
2. Register a bounded diagnostic with correct, zero-input, source-matched wrong-input
   and true no-prefix conditions. Audit all visual side channels. Keep the no-prefix
   condition distinct because sequence length/positions differ; do not replace the fixed
   official evaluator with this diagnostic. A new runner/registration is required; do not
   alter or rerun the completed v3 registration.
3. If execution is authorized, compare a single candidate against a common parent/control,
   with fixed Train identities, RNG/reset policy, terminal checkpoint and full counted
   update/exposure/forward/generation/time budgets. A multi-update extension must have
   its own fixed accounting; the existing one-step runner is not such an implementation.
4. Use the observed failure to choose one intervention: bridge initialization/normalization,
   visual conditioning or residual architecture, routing/capacity, objective weighting,
   or training schedule. These are hypothesis families, not preselected winning changes.
5. Only after mechanism gates pass, register fair Train/Development comparisons with
   fixed generation metrics and task protections. Development repeatedly used for
   selection remains exploratory. Multi-seed confirmation must report every seed.
6. Freeze a unique candidate before unconsumed independent/official evaluation. No new
   independent confirmation dataset is currently established. Do not relabel consumed
   Calibration/Development/Native cohorts as new holdout data.

## Fixed evaluation and SOTA criteria

Research may change `agrimoe/models`, `agrimoe/losses`, `agrimoe/trainers` and explicitly
registered training entrypoints/configs/tests. This is not permission for sweeping
unregistered edits or silent evaluator changes. Existing splits, scorer, prompt,
generation settings, metric aggregation, checkpoint selection, task protections and
frozen assets are not tuning knobs. New diagnostic metrics are registered separately.

The development primary remains fixed dataset×task macro Token F1, with micro F1, EM,
per-task regression and grouped uncertainty. Earlier development gates (macro gain at
least .02, paired CI lower bound above zero, each task drop at most .02, micro not lower)
are screening thresholds requiring prospective registration, not a definition of SOTA.

Before a SOTA claim, establish the exact benchmark/version/official split and metrics,
relevant current strong methods, reproducible comparable baselines, parameter/model
scale, extra-data policy and training/inference compute. Require fair comparisons,
all registered seeds and unconsumed independent or legitimate official evaluation.
Without those prerequisites, report only the demonstrated diagnostic/development effect.

## PR, failure and stop policy

- Preserve source, registration, budget and negative/failed results. Never rewrite a
  completed run to turn failure into success, choose a lucky seed or silently change gates.
- Effectful research changes require their preregistered effect and protection gates,
  relevant CPU tests, independent audit and required remote checks before merge.
- Fixes without a performance claim need their correctness checks; they are not promoted
  as model improvements. Do not bypass an existing required full-suite/audit failure.
- PR #1 currently has a passing hosted portable job and a failing full job (52 historical
  dependencies). It remains draft/unmerged. Resolve or properly review the necessary
  audit governance; do not quietly drop the full job or weaken branch protections.
- No direct main pushes, force pushes, private-asset uploads or interference with another
  user's GPU process. No additional devices, paid calls or unbounded retries.
- Nonfinite values, frozen-state drift, resource exhaustion, provenance mismatch or budget
  exhaustion stop the current run. No automatic budget extension to pursue a better score.

## Proposed first resource envelope — NOT YET APPROVED

- GPU0 UUID `GPU-cda6fe81-63da-c256-362d-226bd355b6e1`, shared use, one worker at a time.
- Allocator cap 20 GiB; require at least 24,000 MiB free immediately before launch.
- At most 4 GPU-wall-hours total, including control, candidate, diagnostics, evaluation,
  startup and failed executions; count worker wall time while assigned to the GPU.
- At most 8 candidate/control trials; each trial's combined GPU worker time at most
  1,800 seconds. Both limits apply; unused trial count never permits exceeding total time.
- Zero automatic execution retries. Resource-unavailable preflight defers rather than
  kills other jobs or silently changes device. Exact sample/update/forward budgets must
  be frozen in each trial before execution and within the approved campaign envelope.
- Diagnostic Train use first; no new raw Train/Development asset access until the exact
  referenced data scope is registered within the approved campaign. Sealed Test/Native
  labels, references and predictions remain outside this envelope.

These are proposed caps for approval, not measured consumption or executable commands.
No new GPU run has started under this document.

## CPU implementation progress

The paired measurement component is now implemented in
`scripts/agrimoe_visual_condition_probe_v1.py`; see
[the source audit and measurement contract](AGRIMOE_VISUAL_CONDITION_PROBE_20261020.md).
It distinguishes zero/wrong visual views from the scoped no-prefix ablation, verifies
per-cell replay before proceeding, and explicitly does not claim model-wide text-only.
The relevant synthetic CPU group passes 73 tests, including 32 new helper tests.
Collection does not summarize before the outer runner seals measurements.
This is not a new model score or executable/authorized GPU runner. Full resource/data
registration, counters, watchdog, sealing and independent audit are still needed.
