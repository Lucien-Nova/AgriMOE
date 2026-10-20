# Projection freeze: audited negative result

Matched species-pair objective, common parent, LR1e-5, one update per arm, four repeatedly
consumed Train examples. No Dev/Test/Native or SOTA/generalization claim.

| Arm | Correct CE after | Zero visual | Wrong visual | No-prefix | Trainable elements |
|---|---:|---:|---:|---:|---:|
| control | 3.707725972 | 3.724226177 | 4.128368080 | 6.800053358 | 1792281 |
| candidate | 3.658045560 | 3.656574622 | 3.632016614 | 6.800053358 | 1265433 |

## Decision

**Effect gate rejected.** Candidate CE is lower than paired control, but both visual
advantages do not improve and the second-source interaction collapses from 1.932569
to 0.020884. First source improves -0.250000 to -0.125000 but remains negative.
Do not merge or promote this candidate, or silently redefine success as CE alone.
The control exactly reproduces the preceding paired step. Projection parameters are
independently checked equal to parent in the candidate. Its update is therefore not
merely language-damaging: it also contributes substantial image-matching behavior.
This does not establish a unique cause or an independent generalization effect.

## Execution and limits

- Runtime source `9f824072cc108ef4f8afa6fb61aebc94b22b9125`, controller `cb15881a3bfa575b9b7a10e30e6a5155402bf1f7`.
- CPU_AUDIT_PASS: independent small-checkpoint, per-arm whitelist/element count, scalar and 240-event audit; no GPU replay; full-base invariance runtime-only.
- 2 updates /4 backwards, 80 Stage2 /160 LM sample forwards, 0 generation; fresh AdamW, same input/seed/mode.
- Wall 396.886s, peak Torch reserved 7690MiB, 20GiB allocator cap.
- Campaign 3/8 conservative 1800s slots, 5 remain. No refunds or foreign-process signals.
- Parameter/backward compute differs; no parameter/FLOP matching claim. No raw matrices, logs or checkpoints uploaded.
- Next hypothesis: retain learnable output mapping and balance paired pressure with CE, in a new prospectively registered trial. No repeat of this completed ID.
- Required historical CI/audit failures remain unresolved; PR stays draft/unmerged.
