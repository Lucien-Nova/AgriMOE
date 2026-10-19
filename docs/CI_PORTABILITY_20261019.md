# CI portability diagnosis and partial repair

## Original remote failure

PR #1 head `2694642`, Actions run `39241770065`, job `118024041645`:
installation and `import agrimoe` passed; pytest failed during collection.
Logs showed missing repository-local `scripts` imports and undeclared `pyarrow` / `rouge_score`.
Actions log access now works with the updated credential; this is no longer a permissions blocker.

## Minimal changes

- Add an explicit local `scripts` package and invoke the complete suite with `python -m pytest`.
- Declare runtime data/scoring dependencies and test extras consistently in pyproject.toml/setup.cfg.
- Match the locally verified PyTorch 2.7.1 / torchvision 0.22.1 pair using CPU wheels;
  constrain Transformers to the locally verified 4.54.1 and PEFT to 0.16.0 in CI.
- Disable GPU visibility and Hugging Face model downloads in hosted CPU CI.
- Fix one test's mock isolation: `from scripts import ...` can reuse a parent-package attribute
  cached during collection, so replace/restore that attribute as well as sys.modules.
  An additional assertion verifies that the fake selector is actually called exactly once.

No historical sampler, scorer, acceptance threshold, or test assertions were relaxed.
No tests were deleted, excluded, or automatically skipped. The remote job still runs the full suite.

## Local experiments

Used the existing GFM Python environment, not a freshly installed dependency environment.
Source was extracted from Git into a temporary checkout, then overlaid with the proposed changes.
No local datasets, weights, caches, raw predictions or historical outputs were copied into it.

- Focused regression: **73 passed**.
- Complete collection: **4,485 tests collected**, exit 0.
- Diagnostic execution with `--maxfail=10`: **824 passed, 10 failed**; this is not a full-suite pass.
  Before the mock fix it was 821 passed, 10 failed, including the mock-isolation failure.

Examples of remaining failures:

- `test_real_config_metadata_only_smoke`: missing historical completion_audit.json.
- Generated external report tests: missing historical outputs directories and analysis.json.
- Frozen training-lock tests: missing checkpoint_selection.json bound by the original registration.

These tests audit external historical assets, not only portable synthetic fixtures.
A clean Git checkout intentionally does not contain those assets. Do not fabricate reports,
copy sealed references into Git, weaken hash checks or hide these failures to make CI green.

## Merge decision and follow-up

The v3 Train diagnostic effect gate remains passed, but whole-project CI is not confirmed passing.
Keep PR #1 draft/unmerged. The import/dependency repair is only a partial CI repair.

A further change needs an explicit design for portable synthetic unit fixtures versus real historical
asset audits. Any asset-backed audit must retain its original checks and have an approved execution
location/data scope; there is no approved hosted-CI upload of sealed Test/Native assets.
No new GPU experiment was run for this CI repair.

## Second remote collection check

Run `39243961529` installed the tested CPU stack and project extras successfully,
but revealed that the local GFM environment also supplied undeclared `peft`.
Added PEFT to the development extras and pinned its tested 0.16.0 version in CI.
Some sibling-script import errors occurred after broad ModuleNotFoundError fallback handlers;
fix the missing underlying dependency before changing those historical scripts.
This remote run was not a passing CI result; the next complete rerun is pending.

## Full remote suite after dependency repair

Run `39244476227`, source `8dac333`: **4,415 passed, 64 failed, 6 skipped**;
there were no remaining missing-module errors. Existing skips were not added by this repair.
The remaining failures include historical-asset/resource dependencies and two portable fixture defects:
vision-boundary tests bypassed initialization but omitted max_sequence_tokens; the workspace-path
assertion assumed the local clone name. Only fixtures were corrected, preserving boundary tensor
assertions and exercising the existing resolver with three distinct temporary project directory names.
No production model, scorer, resolver or frozen protocol was changed.

After these fixture repairs, the expanded focused regression set passed **84 tests**.
The latest complete remote result above belongs to the pre-fixture-fix commit; the new full
rerun must be checked separately and is not claimed passing.
