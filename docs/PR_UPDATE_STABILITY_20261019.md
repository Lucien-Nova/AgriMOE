# Draft PR: bounded single-step stability diagnostic

Status: OPEN DRAFT PR — https://github.com/Lucien-Nova/AgriMOE/pull/1
The experiment branch is pushed; main is unchanged. The v3 diagnostic effect gate passes, but remote CI is not confirmed.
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
54 relevant CPU tests pass. No automatic retry was performed. After explicit new user approval, v3 ran successfully and passed independent CPU audit; see the v3 results below.

## Merge gates

- Relevant tests and independent CPU completion audit pass.
- Exact registered budget, frozen invariants and independently restored arms.
- Candidate delta advantage exceeds registered tolerance.
- Candidate correct-image loss decreases beyond tolerance; neither source regresses beyond tolerance.

Current v3 diagnostic effect gate: PASSED. CI log access is now available. Import/dependency and mock-isolation repairs are on this branch, but full-suite portability remains blocked by historical assets absent from Git. Keep draft/unmerged until all required checks are genuinely satisfied.
No weights, raw answers/predictions, references or credentials are included in this branch.

## Remote status

Initial push was blocked by missing credentials; authentication was subsequently configured and
the branch was pushed with Draft PR #1 created. The historical failure report retains the remote
status at experiment time. The controller repository still points to Karpathy upstream and has
not been pushed there. No merge has occurred. The separately authorized v3 run completed; no additional training was started.

## Authorized v3 result

| Arm | Before crop CE | After | Delta |
|---|---:|---:|---:|
| LR1e-4 | 4.075058 | 4.954699 | +0.879641 |
| LR1e-5 | 4.075058 | 3.638660 | -0.436398 |

Both sources improve under LR1e-5; CPU_AUDIT_PASS, exact budget, frozen invariants,
and registered diagnostic gates pass. This is four-example Train evidence, not SOTA or
formal-model promotion. Candidate zero-visual CE (3.587707) remains lower than correct-image
CE (3.638660), so reliable visual grounding is not established.

Evidence: `experiment_results/update_stability_20261019_v3_summary.json` and
`docs/AGRIMOE_UPDATE_STABILITY_METRICS_20261019_V3.md`.

## CI portability follow-up

See `docs/CI_PORTABILITY_20261019.md`. Focused regression: 73 passed; isolated full collection: 4,485 tests; diagnostic execution stopped at 824 passed / 10 failures requiring historical assets. No tests were removed, excluded or skipped. Remote full-suite rerun is pending, not claimed green.

Latest CI follow-up: missing PEFT is now declared and pinned to the tested version. Full remote run `39244476227` at `8dac333` reached 4,415 passed / 64 failed / 6 existing skips with no missing-module errors. Two portable fixture defects were then fixed without altering production code; expanded focused regression: 84 passed. Historical-asset audits remain unresolved; no full-suite success or merge is claimed.
