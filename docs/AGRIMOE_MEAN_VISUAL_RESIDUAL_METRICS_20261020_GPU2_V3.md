# Train64 mean-visual residual: audited valid negative pilot

v1 failed before model/data loading (provenance spelling); v2 failed initial sentinel
accounting (PEFT direct-forward hook mismatch). Both immutable failures remain charged.
Reviewed v3 completed the planned training/generation and independently CPU-audited.
This is not a rescue of failed scores or a repeated completed checkpoint selection.

| Group | Macro-source Token F1 | EM | CDDM F1 | PlantExpert F1 |
|---|---:|---:|---:|---:|
| parent_correct | 0.4125 | 0.0625 | 0.8250 | 0.0000 |
| control_correct | 0.4125 | 0.0625 | 0.8250 | 0.0000 |
| candidate_correct | 0.4125 | 0.0625 | 0.8250 | 0.0000 |
| candidate_zero_visual | 0.4125 | 0.0625 | 0.8250 | 0.0000 |
| candidate_wrong_visual | 0.4125 | 0.0625 | 0.8250 | 0.0000 |

## Rejection and collapse evidence

**Prospective pilot gate failed.** F1 gain and correct-over-zero/wrong gain failed.
Every generation group has2 unique strings across16 rows. Corresponding row outputs
are identical between parent/control/candidate and correct/zero/wrong, not just equal
aggregate F1. High CDDM F1 with low EM is not reliable crop identification evidence.
No raw strings or references are published. Do not promote/merge on teacher CE alone.
Candidate residual weight L2 0.03186584, control0; its optimizer completed16steps.
Candidate correct probe full-answer CE 1.30583096, control 1.43080388.
Probability changes did not cross the greedy decision boundary into useful generation;
the audit cannot identify a unique root cause or prove the entire image path absent.

## Contract and resource evidence

- Runtime source `c305bc8ba7630ce616386c96e2c83c795a295c2c`, controller `4804cdd1350cc53aac2918df85c6acc1c3a5b080`, config SHA `6e15bda268fea151bc2af8736838c790f188a70706fc8d3bb8dfa4b5d47f3e47`.
- Same64 Train/16 Train-derived probe; parent may have seen probes. No Dev/Test/Native access, independent confirmation or SOTA claim.
- Parent-equivalent zero init, full-answer CE, fixed final16updates/arm, same stream/seed/optimizer/mode/greedy contract; candidate has additional trainable parameters, no FLOP matching claim.
- Independent CPU_AUDIT_PASS: parent sentinel, small checkpoints/frozen zero control, persistent optimizer steps, fixed refs/scoring,378 requests, seals/receipt. Full base runtime-only; no GPU replay.
- Exact32updates/128backwards,388Stage2/296teacherLM,112generations with 560 LM calls (cap10752).
- GPU2 wall 300.250s; peak Torch reserved 6604MiB (cap20GiB).
- Global 8/8 reservations, 14400s reserved; actual launcher wall sum 1385.212s is reported separately, not equated to active GPU kernel time.
- No refunds, no new ledger, no ninth GPU job; other users/processes not signaled. CPU analysis and evidence review may continue within existing data boundaries.
- Weight/optimizer/raw generation/ref/loss rows remain local; only reviewed aggregates and hashes go to Git.
- PR #8 remains Draft; necessary historical full-CI failures and model-validation requirements are not bypassed.

Further model/seed/Dev studies require another explicit resource envelope. Next CPU
work can inspect collapse/conditioning/metric interpretation and plan a fair larger
comparison, not declare SOTA or silently increase updates/generation/budget.
