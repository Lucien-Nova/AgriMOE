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

## Explicit test layers (2026-10-20)

A fresh tracked-source-only checkout at `456d935`, using the existing GFM environment,
completed with **4,422 passed, 59 failed, 6 pre-existing skips**. This is a local
result, not a new remote CI result or a fresh dependency-install verification.
All 59 failures require historical outputs, external protocols/cache records,
or a hash-frozen resource absent from Git. The exact node IDs and dependency reasons
are reviewed in `.github/historical-test-assets.json`.

- `python -m pytest` remains the default complete suite, with all assertions unchanged.
- `python -m pytest --ci-layer portable` selects the complementary portable tests.
- `python -m pytest --ci-layer historical` selects the asset-backed audits and must
  only be executed with separately approved asset/data scope. Some inspect sealed
  evaluation artifacts; a CPU-only setting is not sufficient authorization.
- Both explicit layers require complete collection. Stale manifest node IDs fail closed;
  newly added tests belong to portable by default. No test is automatically moved
  to the historical layer based on failure or missing files at runtime.
- The existing full `unit-tests` Actions job remains unchanged. An additional portable
  job provides actionable code feedback, **not permission to merge**. Do not drop the
  full check from branch protection merely because the portable check passes.

The historical audit still requires a reviewed asset execution location/scope.
No self-hosted runner was installed, no private assets were uploaded, and no historical
report was fabricated. Thus this partition alone does not resolve the full merge gate.

## Credential cache and safe re-authentication

The target repository's local Git credential helper is configured for **30 days**
(`cache --timeout=2592000`). `scripts/check_github_access.py` can check repository
Contents write access without printing credentials. It does not confirm Actions,
Pull Requests or Workflow permissions. Its opt-in cache operation defaults to 720 hours
and invokes only Git's memory cache, never a plaintext credential-store helper.

In an interactive Bash terminal at the project root:

```bash
read -rsp 'GitHub token (hidden): ' GITHUB_TOKEN; printf '\n'
export GITHUB_TOKEN
/home/remote/anaconda3/envs/GFM/bin/python -m scripts.check_github_access --cache-env-token --cache-hours 720
unset GITHUB_TOKEN
```

Do not paste the token in chat, shell command arguments, repository files or logs.
A token's GitHub-side expiration remains unchanged. Rebooting or stopping the cache
process clears the memory cache early. This is not a durable one-month secret vault.
An empty/expired cache cannot be restored without providing the token again.

The isolated portable-layer run completed with **4,442 passed, 6 pre-existing skips,
59 explicitly deselected historical audits**, in 74.57 seconds. This includes the
initial 20 tool/layer regression tests. Two subsequently added 30-day-cache tests
were run in the focused group (**22 passed**); they are not included in the 4,442
count. Ruff F checks and `git diff --check` passed. No complete-suite/remote pass
or historical audit pass is implied by these results.

## Authorized metadata-only investigation and fixture repair (2026-10-20)

The user approved path existence checks plus necessary registrations/protocols and
non-per-example metadata. Sealed Test/Native contents, predictions/references, tensor
loads, GPU work, re-scoring and historical-file modifications remain prohibited.
See `docs/CI_ASSET_INVENTORY_20261020.md`: 28 first-hop/known calibration paths checked,
26 present, two absent at the referenced locations but with adjacent protocol files.
Existence is not a content/hash audit; no frozen path or hash was rewritten.
Two existing frozen training-lock metadata audits passed locally.

Seven previously failing tests are now portable: the two suites' epoch/seed/output
rejection tests plus the extended lock's static resource-policy assertion. Synthetic
calibration-selection JSON is created only in disposable temporary directories, with
computed SHA256 bindings and placeholder winner identities clearly confined to fixtures.
The real loaders still validate the complete synthetic lock; no production checks are
mocked or disabled. Both original real frozen-lock tests remain unchanged. Four new
regressions cover valid synthetic lock/run requests and rejection of a corrupted
selection-file hash, for each loader.

Focused lock checks: **17 portable tests passed**, plus the **2 original metadata audits**.
A new isolated tracked-source-plus-reviewed-diff checkout (no server assets copied)
completed the default full suite: **4,455 passed, 52 failed, 6 pre-existing skips**.
The manifest now lists 52 remaining asset-dependent tests rather than the original 59.
The complete CI job still executes all tests; a portable pass never authorizes merge.

The corresponding isolated portable run passed: **4,455 passed, 6 existing skips,
52 explicitly deselected historical tests**, in 75.41 seconds. Both full and portable
runs use the existing GFM environment, not a fresh dependency installation. Remote
results for these new commits must be verified independently after push.

## Remote-only image fixture defect and isolation correction

The first remote portable run at `7692736`, run `39362269223`, failed with
**2 failed, 4,453 passed, 6 existing skips, 52 historical tests deselected**.
Both failures were in `test_w24_full_semantic_formal.py`: two tests used an absolute
server AgMMU image path instead of a portable fixture. Consequently the earlier local
source-copy runs were **not fully asset-isolated**: these two tests still read/decode
that existing image through the absolute path. The image was not displayed or uploaded;
no corresponding labels/references/predictions were read and no model was run.
The earlier broad no-asset-access characterization must not be relied on.

The tests now create a 32x32 black PNG in pytest's temporary directory and truncate its
IDAT payload. Strict decoding must still raise OSError; tolerant decoding must still
verify both the actual file SHA256 and the independently known black RGB-pixel SHA256.
Corrupt file and pixel hashes must be rejected and the Pillow global flag restored.
The production retry implementation is unchanged; the tests remain in the portable layer.
Focused regression: **8 passed**.

At that first remote head, the full job separately reported **54 failed / 4,453 passed /
6 existing skips** (52 historical dependencies plus the two absolute-image fixtures).
After replacing the image fixtures, an isolated portable run passed **4,455 tests**
with **6 existing skips / 52 historical deselections**. An additional Python `open`
audit hook denied the original server research directory and recorded **zero attempted
opens** during that run. This is a diagnostic guard, not an OS/subprocess sandbox.

## Nondeterministic host PID fixture — 2026-10-20

At `1b72f96`, remote portable run `39366652813` reported **2 failed / 4,487 passed /
6 existing skips / 52 historical deselections**. The failures were both in
`test_gpu_guard_allows_cotenant_but_keeps_memory_margin`: the test mocked an nvidia-smi
PID of 999 but still read the live `/proc/999` UID and assumed that PID did not exist.
On this runner it existed with UID 0; other runners had passed. This was a fixture
isolation defect, not evidence of a changed GPU safety policy or probe regression.

The test now uses a fixed synthetic own PID and a module-local fake process-stat
interface, covering both a missing foreign PID and a known synthetic UID. It checks
that only the foreign PID is inspected, preserves all launch/runtime memory-margin
accept/reject cases and verifies the own PID is excluded. No production guard,
foreign-process policy, physical GPU binding or registration changed. No real GPU
or process filesystem is accessed by the repaired test.

Focused probe/bridge/stability/resource-guard group: **90 passed**. Existing tests
were neither skipped nor weakened, and the historical audit manifest is unchanged.
The new head's remote full/portable result must be independently verified.
