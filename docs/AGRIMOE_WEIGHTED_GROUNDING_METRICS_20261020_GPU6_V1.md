# Reduced pair pressure: audited negative result

Same four consumed Train inputs and parent, one fresh-AdamW step per arm, full bridge,
LR1e-5. Candidate CE+.1*(original pair-CE), control CE. No Dev/Test/Native or SOTA claim.

| Arm | Correct CE | Zero visual | Wrong visual | No-prefix |
|---|---:|---:|---:|---:|
| control | 3.638660252 | 3.587706655 | 3.682287335 | 6.800053358 |
| candidate | 3.624664009 | 3.513173372 | 3.475923255 | 6.800053358 |

## Decision

**REJECTED under unchanged prospective gate.** The small CE improvement versus control
does not establish useful image conditioning: zero/wrong views outperform correct,
and both source interaction margins worsen. The lower weight is not a rescue of the
failed paired recipe. Do not promote or merge it, relax criteria or choose a lucky state.
Control reproduces the previous CE step exactly. The weighted micro-loss was independently
recomputed from sealed training matrices, not inferred from a config label.

## Audit and budget

- Runtime `704e1e5a0359464115ce37252356b09dcb1fd012`, controller `0369951eac34abe6ddfb458681fc26fd051658db`; selected approved GPU6 after GPU4 became busy.
- CPU_AUDIT_PASS: independent small checkpoint/delta, micro-loss, scalar/gate/240-event audit; full frozen base runtime-only, no GPU replay.
- Wall 292.245s; peak Torch reserved 7690 MiB; 20GiB allocator.
- 2 updates /4 backwards; 80 Stage2/160 LM samples, 0 generation. No extra forwards for loss reconstruction.
- Campaign 4/8 slots conservatively reserved, 4 remain; device change does not reset ledger.
- Raw matrices/weights/logs remain local. No other process signaled; no same-registration retry.

## Next scientific work

Stop indefinite tuning on four examples. Source-specific gradient conflict remains a
hypothesis, not proven by optimizer-update cosines. A direct gradient audit and a new
prospectively selected larger Train/fixed evaluation contract are more useful than
another unregistered weight scan. Existing pack is 64 Train/16 probe, probe not unseen
to parent; it must never be called an independent confirmation cohort.

PR #6 remains draft/unmerged; required full historical CI failures are not bypassed.
