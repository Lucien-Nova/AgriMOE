# Draft PR: bounded single-step stability diagnostic

Status: OPEN DRAFT PR — https://github.com/Lucien-Nova/AgriMOE/pull/1
The experiment branch is pushed; main is unchanged and the effect gate remains not passed.
Branch: `autoresearch/update-stability-20261019-v2`; proposed base: `main`.

## Scope

Introduce the bounded Train-only crop-CE learning-rate diagnostic, exact forward/update budgets,
independent CPU audit, resource/timeout guards, tests and PR workflow. No formal model promotion.

## Actual v2 result

The GPU worker loaded the model and completed its first pre-update measurements, then failed in
baseline contract validation before optimizer construction. No optimizer updates occurred, no
valid performance summary or completion audit was produced. Do not merge on effect grounds.
The four-condition baseline included correct_replay but was incorrectly passed as the
three-condition after-state. This is an infrastructure bug, not evidence that the model hypothesis failed.

Evidence: `experiment_results/update_stability_20261019_v2_failure.json`.
Source and controller commits, config/plan hashes and local evidence hashes are preserved there.
Inferred forward counts are explicitly marked as inferred, not independently audited.

## Minimal fix

Separate baseline-only measurement/replay validation from post-update summarization.
Regression tests exercise the actual pre-update helper with four conditions and reject invalid replay.
54 relevant CPU tests pass. No automatic GPU retry; v3 configuration is disabled and pending new approval.

## Merge gates

- Relevant tests and independent CPU completion audit pass.
- Exact registered budget, frozen invariants and independently restored arms.
- Candidate delta advantage exceeds registered tolerance.
- Candidate correct-image loss decreases beyond tolerance; neither source regresses beyond tolerance.

Current effect gate: NOT PASSED (no valid measurements). Keep as draft/unmerged.
No weights, raw answers/predictions, references or credentials are included in this branch.

## Remote status

Initial push was blocked by missing credentials; authentication was subsequently configured and
the branch was pushed with Draft PR #1 created. The historical failure report retains the remote
status at experiment time. The controller repository still points to Karpathy upstream and has
not been pushed there. No merge or additional GPU attempt has occurred.
