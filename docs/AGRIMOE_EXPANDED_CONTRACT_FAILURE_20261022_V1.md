# Expanded contract v1: failed, charged, not promoted

The first new-campaign opportunity ran for 125.134 seconds and failed after 12 parent
Development generations and 32 control Train requests. The trace records 44 Stage2
and 329 language-model forwards. Eight control optimizer steps are inferred from the
exit location, not independently verified sealed optimizer reports. Candidate training
never started. There is no measurement seal, completed CPU audit, or valid performance
result. Original v1 source, registration and private failure evidence remain unchanged.

## Diagnosis and minimal prospective correction

`train_agrimoe_expanded_contract_v1.worker` captures `runtime_contract` before enabling
any arm's gradients. `active_names` correctly enables bridge/LoRA parameters. Thus
`any_requires_grad` changes from false to true and the compound frozen/runtime guard
must reject. The previous v4 runner instead captures controls after arm activation.
The failed compound assertion does NOT establish that all frozen tensors were unchanged;
no such claim is made from the incomplete run.

New `scripts/agrimoe_arm_integrity_v1.py` captures the contract after activation and
checks the exact named-parameter gradient whitelist, eval mode, runtime controls,
and hashes of all non-active state_dict tensors (including buffers). The CPU regression
reproduces the original mismatch, permits a real optimizer update of active tensors,
and rejects mutations to frozen parameters/buffers, gradient flags, mode and runtime.
The helper is prospective only: it has NOT been integrated into a new registered runner
or verified on the real model. This is not a successful integrity trial.

## Counts and next-stage boundary

- Used 1/8 opportunities; failure charged one full 7200-second reservation.
- Remaining at most 7 opportunities / 50400 reserved seconds (14h), no refund or addition.
- Campaign and workflow execution remain disabled; no automatic retry of v1.
- Downstream baseline/training stages remain gated by integrity verification and separate
  preregistration. This document is not an execution authorization for a replacement.
- Confirmation remains unavailable: known 4867 Development records were consumed.
  The confirmation allocation cannot become another tuning trial.
- Expanded 512 Train / 192 consumed Development pack exists; these are not an independent
  confirmation set, nor seven-dataset SOTA coverage. No sealed Test/Native access.
- No merge: no passing performance gates, completed independent audit or confirmed full CI.

Aggregate report: `experiment_results/expanded_contract_20261022_v1_failure_summary.json`.
Raw generations, semantic targets and request evidence remain in ignored local outputs.
