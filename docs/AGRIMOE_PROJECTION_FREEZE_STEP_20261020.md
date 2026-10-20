# Projection-freeze training-policy diagnostic

## Evidence and prospective hypothesis

The paired-loss step improved visual advantages but failed its registered gate:
CE 3.707726 versus CE-only control 3.638660, first-source interaction -0.250 versus
-0.125. Posthoc optimizer-update geometry showed the largest change in
`visual_to_language` (difference L2 .007042, cosine .528); this is not a proof of
source-gradient conflict. No-prefix CE 6.800 versus correct 4.075 also warns against
removing useful prefix/context.

This new experiment changes one training policy: both arms use identical frozen-source
species-pair loss and LR1e-5; control trains the full registered bridge, candidate
freezes **all `visual_to_language.*` tensors**, including normalization and affine
bias/weights, and trains the remaining bridge. Freezing projection does not guarantee
an unchanged prefix because upstream queries still change. This is a hypothesis,
not an established architectural fix or a reinterpretation of the rejected run.

## Fixed contract

New schema `agrimoe.projection_freeze_step.v1`; the old grounding schema/config remains
supported unchanged. Same pinned four consumed Train examples, parent, seed, fresh
AdamW per arm (WD.01, betas .9/.999, eps1e-8, clip1), BF16 eval-with-grad, capacity2,
noise0, auxiliary0, fixed single final update and no best-checkpoint choice. No new
Dev/Test/Native or inference label conditioning. Actual UUID selected before registration.

Budget unchanged: 2 updates /4 backwards; training 8 Stage2/16 LM, evaluation 72/144,
overall 80/160 sample forwards, 0 generation, one <=1800s campaign slot. Parameters
and backwards compute differ between arms; do not claim parameter/FLOP matching.

Full initial persistent state_dict fingerprints must agree across restores. Active and
frozen subset hashes are **not compared across arms** because subsets differ; each
arm's frozen subset must remain unchanged. Independent CPU audit derives each exact
whitelist from registration + original role metadata, verifies the frozen candidate
projection tensor-by-tensor against parent, and checks actual trainable element count,
small checkpoints, seals, scalar summaries, clipping, 240 events and global receipts.
Full-base invariance is runtime fingerprint evidence only; no independent GPU replay.

The existing prospective diagnostic gate is retained: own CE decrease, CE not worse
than matched control beyond tolerance, both zero/wrong advantages and both source
interaction margins improve, neither source CE regresses. A partial tradeoff fails.
A pass only motivates follow-up, not model promotion/SOTA; four reused Train samples
are not independent confirmation. Control should reproduce the prior paired update;
report any discrepancy and stop rather than selecting a new parent/gate.

## Safety and delivery

New branch/PR dependent on #4; no edits to completed registrations or local evidence.
Default template `configs/development/agrimoe_projection_freeze_step_20261020_v1.json`
remains disabled. Execution requires a separately frozen, approved registration and
controller plan. Reuse the same 4 GPU-wall-hour/8-slot ledger (currently 2 slots spent),
20GiB allocator, >=24000MiB free, single worker, offline/no telemetry, no automatic
retry or signaling foreign processes. Matrices/weights/logs remain local; publish
reviewed aggregates/hashes only. No merge while necessary checks/audits are unresolved.

Focused CPU command:

```bash
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
 /home/remote/anaconda3/envs/GFM/bin/python -m pytest -q \
 tests/test_agrimoe_grounding_step_v1.py \
 tests/test_diagnose_agrimoe_prefix_ablation_v1.py \
 tests/test_diagnose_agrimoe_update_stability_v1.py
```

After the element-count guard, 109 passed; the new/old synthetic worker flows,
policy validation, independent audit and re-sealed frozen-projection corruption
rejection are covered. These are CPU synthetic results, not real GPU/model scores.
