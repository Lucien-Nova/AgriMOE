## PR identity and dependency
- Change type: model/training/inference behavior | engineering/test/docs
- Single hypothesis or independent fix (do not mix unrelated experiments):
- Base branch / validated parent commit:
- Dependency PR(s), if stacked; retarget/review plan after dependencies merge:
- Registration / experiment ID (or why no model experiment applies):

## Hypothesis and scope
- Single factor:
- Parent/data/code registration:
- Train/Dev only; no Test-based selection:

## Budget and evidence
- Registered versus actual updates, exposures, forwards, GPU time:
- Baseline/control/candidate results, all registered seeds, and per-source/task regressions:
- CPU tests, seal, independent audit, evidence hashes:
- Failures and limitations:

## Merge decision
- Decision: draft/pending | merge eligible | rejected/negative (with reason)
- [ ] This PR contains one independent improvement; dependencies and base are explicit
- [ ] Model behavior change: pre-registered effect and non-regression gates pass; engineering-only change: correctness evidence and explicit no-performance-claim rationale supplied
- [ ] Necessary remote checks, relevant tests and required independent audit pass; no required failure bypassed
- [ ] No frozen assets, labels, or evaluator changes
- [ ] No raw predictions, references, credentials, or weights included

A diagnostic improvement is not SOTA or formal model promotion. Preserve negative results; do not merge on metric grounds if gates fail.

Open Draft PRs may track work before effects are known. Do not mark research changes
merge-eligible from a test pass alone. Negative results keep their budget, branch and
reviewed evidence; do not change metrics/gates after execution or retry beyond approval.
After merging a dependency, recheck the resulting diff and necessary checks before
integration. Merge authorization does not authorize direct main pushes or budget expansion.
