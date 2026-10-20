# Stable-LR one-step grounding objective comparison

## Hypothesis and limits

The GPU4 frozen-parent probe found correct-image crop CE 4.075058, zero visual 3.832773,
wrong visual 3.882832, and no prefix 6.800053. Prefix/context helps, but image-specific
utility is not established. The next hypothesis is that crop CE can optimize a useful
language/task prefix without enough image matching pressure. At the previously stable
LR 1e-5, the existing paired objective may improve matching versus CE alone.

This is not a repeat of the old 32-update LR1e-4 paired experiment: the intervention
between arms is only the objective, both arms use the same stable LR and one update.
It remains a four-consumed-Train mechanism diagnostic, not generalization or SOTA.

- Control: frozen-source `crop_ce` objective.
- Candidate: frozen-source `species_pair` = CE + 0.5 absolute matching penalty +
  0.5 interaction penalty (margin1). The source function and input assets are SHA-bound.
- Identical parent/restores, all 91 registered bridge tensors, fresh AdamW per arm,
  LR1e-5, WD.01, betas(.9,.999), eps1e-8, clip1, eval-with-grad, BF16, noise0,
  capacity2 and zero auxiliary weight. Frozen language/LoRA/MoE remain unchanged.
- Same four Train inputs, source-matched pair questions and target-token contracts.
  Ground truth is used for the Train loss, never as inference conditioning.
- Before: correct/replay/zero/wrong/no-prefix. After: correct/zero/wrong/no-prefix.
  There is **no fabricated terminal replay** and no best-checkpoint selection.
- Per arm exactly 2 backward calls and 1 optimizer update. Both arms total:
  2 updates, 4 backwards; training 8 Stage2 /16 LM sample forwards;
  evaluation 72 Stage2 /144 LM; overall **80/160**, 0 generation.
- Fixed final state; same four loss graphs traversed even for CE control.

Each before matrix is sealed and checked for cell replay and historical parent CE
before constructing the optimizer. All full evidence/checkpoints are sealed before
final effect summaries. Module hooks check phase, arm, prefix state, gradient mode,
240 calls and the same micro-batch1 sequence, not just the historical counters.
Setup forwards are forbidden. The unchanged single-update helper verifies fresh
optimizer, clipping, whitelists, finite state, unused tensors and frozen base values.

## Prospective diagnostic gate (not formal promotion)

All conditions must pass: own correct-image CE improves beyond the registered replay
tolerance; candidate CE is not worse than control beyond that tolerance; both zero-minus-
correct and wrong-minus-correct advantages improve; neither source regresses against
the parent; both correct-matrix interaction margins improve versus control. Failing any
condition retains a negative result; no after-the-fact gate/metric changes. Even a pass
only permits follow-up research and does not authorize model promotion or a SOTA claim.
No Development/Test/Native evaluation or new cohort selection is done here.

Independent CPU audit recomputes scalars/gate/trace without the worker summarizer,
checks SHA-bound evidence and both small checkpoints against the parent (including
update norms/unused and frozen tensors). Full base invariance is runtime fingerprints
only; the report explicitly does not claim independent GPU replay/full-base validation.

## Budget and delivery

New experiment/PR, dependent on PR #3's validated harness. The existing shared campaign
ledger is reused, at most one more 1800s slot, 20GiB allocator cap and >=24000MiB free
before launch. Choose a freshly checked, campaign-approved GPU and freeze its UUID;
never switch an active worker, reset the ledger or automatically retry a failed run.
The default registration remains disabled. A separate execution registration freezes
source/config/plan and approval before model execution. All raw matrices/checkpoints
stay local; Git receives code, registrations, reviewed aggregates and hashes only.

CPU command:

```bash
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
 /home/remote/anaconda3/envs/GFM/bin/python -m pytest -q \
 tests/test_agrimoe_grounding_step_v1.py \
 tests/test_diagnose_agrimoe_prefix_ablation_v1.py \
 tests/test_diagnose_agrimoe_update_stability_v1.py
```

Focused synthetic group: 107 passed, including 18 new tests. This includes mocked
CPU worker/update/seal/independent-audit orchestration, anti-tampering, phase/count/grad
refusals and a gate that cannot hide CE regression behind improved visual margins.
No real model result is implied by those tests. Ruff passes. Required remote/full
historical audits remain necessary; no direct main push/automatic merge.
