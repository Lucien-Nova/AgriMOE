# Stable-LR paired grounding: audited negative result

A fixed one-step, four-consumed-Train diagnostic, not a validation/SOTA result.

| Arm | Before correct CE | After correct | After zero | After wrong | After no-prefix |
|---|---:|---:|---:|---:|---:|
| control | 4.075058103 | 3.638660252 | 3.587706655 | 3.682287335 | 6.800053358 |
| candidate | 4.075058103 | 3.707725972 | 3.724226177 | 4.128368080 | 6.800053358 |

## Decision

**REJECTED under the prospective diagnostic gate.** Candidate improves its own CE and
overall visual advantages, but its CE is worse than control and one source interaction
margin worsens versus control. Partial matching improvement does not justify promotion.
No posthoc threshold change, checkpoint choice, repeat of this completed registration
or fallback promotion of control is allowed. No-prefix remains prefix ablation only.

## Audit and budget

- GPU4, source `02cb4e3e2fd7b16aee50593b15b1447caeebeba4`, controller `1ebb85bedf0acd8b1b100c5919394db20c8dba37`.
- CPU_AUDIT_PASS, independent small-checkpoint/delta and scalar/240-event verification; full base invariance runtime-only, no GPU replay.
- 2 optimizer updates, 4 backwards; 80 Stage2/160 LM sample forwards; 0 generation.
- Wall 252.526s, peak Torch reserved 7690 MiB, 20GiB allocator cap.
- Campaign now 2/8 conservative 1800s reservations, 6 slots remain. No other process signaled.
- Candidate and control small checkpoints, matrices and logs stay local; Git contains aggregate numbers/hashes only.

Next evidence-based hypothesis: objective strength or source-gradient conflict. Larger
data and fixed Development/independent evaluation are still required before model claims.
PR #4 remains draft/unmerged; full required historical CI failures are not bypassed.

## Posthoc update geometry (no new GPU work)

An aggregate CPU comparison of the two saved update vectors found the largest
candidate-versus-control delta difference in `visual_to_language`: L2 ~0.007042,
update-direction cosine ~0.528. Query cross-attention cosine was ~0.661, projector
~0.689. This is optimizer-update geometry, **not raw/source gradient cosine**;
AdamW and clipping transform gradients, so source-gradient conflict is not proven.
See `experiment_results/grounding_step_20261020_gpu4_v1_update_geometry.json`.

A useful distinct follow-up hypothesis is preserving/anchoring the learned language
projection or reducing paired pressure while learning image-conditioned features.
This analysis does not change the rejected gate, select a checkpoint or promote a model.
