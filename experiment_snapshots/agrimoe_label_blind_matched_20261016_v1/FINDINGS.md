# Matched label-isolation attempt: failed before forward, not a model result

## Scientific question remains open
The previous sealed CPU concept intervention established that GT concept labels
can condition Query-Former and routing, unlike blind inference. It did not prove
that removing this pathway will recover accuracy. This attempt planned four
Train samples, 32 updates per arm, identical parent/data/objective/seed, differing
only in concept conditioning. All final image interventions would be blind.

## Actual execution
- Registration and input/runtime hash checks completed.
- GPU0 shared UUID selected with 20 GiB allocator cap; model loaded.
- Exit code 1 at pre-training assert_matched(gt, blind).
- Model sample forwards: 0; generations: 0; optimizer updates/backward: 0.
- No result.json, checkpoints, score files or training history produced.
- No accuracy/F1 improvement can be reported from this attempt.
- No automatic GPU retry or added training budget; frozen entry untouched.

## Engineering cause and minimal proposed correction
The real batch has matching missing token_wavelengths represented by NaN.
Stage2Collator explicitly uses NaN as missing-wavelength metadata. torch.equal
returns false for matching NaNs. The synthetic original seven tests did not
include missing wavelength metadata and therefore missed this preflight bug.
CPU replay of the actual four Train samples verifies all non-concept fields
exactly match when identical missing-wavelength positions are recognized.
This is not evidence of NaN visual features or numerical model instability.

comparison_fix.patch and proposed_run_matched.py.txt preserve the frozen source
and specify the minimal next-version fix: check shape/dtype and permit matching
NaNs only for token_wavelengths. All other numeric differences remain failures;
concept labels remain subject to the finite/zero/mask-false contract.

## Verification
- Seven original contract tests plus seven correction regressions: 14 PASS.
- Regressions include the actual four Train samples, matching NaNs, differing
  finite wavelengths, differing missing positions, dtype mismatch, forbidden
  visual NaNs and forbidden concept NaNs.
- preflight_failure_audit.json records per-field real-sample comparisons and
  four additional synthetic comparator checks, using CPU and no model build.
- Formal aggregate and Native400 SHA256 remain their expected protected values.
- Native references not read; formal Test not rerun; no other process stopped.

## Next bounded action
A separately registered v2 may apply ONLY the comparison correction and retain
both original training arms and their unchanged budgets. This failed attempt
must remain immutable and linked as engineering evidence. Until that run exists
there is no measured EM/F1 or visual-dependence benefit of this repair.
