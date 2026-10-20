# CPU input-feature audit: fixed Train64/probe16 scope

Four-row optimization produced no accepted candidate. Before spending the remaining
campaign on larger training or model surgery, this audit tests whether the existing
cached visual input carries crop information under a fixed simple classifier.
It is not another LLM loss-weight scan, a VQA benchmark or a deployed model improvement.

## Prospective contract (before real cache access)

- Only the exact pack SHA-bound in the original v3 registration. The pack builder uses
  original Train, with64 train/16 probe, eight literal entities per source and source-
  matched answer forms. The probes were excluded from later updates but are **not
  independent/unseen to the parent**. No calibration/Dev/Test/Native file is opened.
- Validate all80 identities, source/pair groups, exact visual hashes, RGB-only modality,
  positive256D finite token tensors and literal target/metadata consistency. Reject
  overlap/corruption without dropping rows or selecting replacements.
- Fixed features: mean of all valid cached RGB tokens. No text, concepts or task ID
  is a classifier feature. Targets from Train annotations are supervision/evaluation
  only. Report each source separately, not as annotation-derived routing for the VLM.
- Per-source standardization from32 Train only (std floor1e-8), L2 normalization,
  cosine nearest class centroid; classes sorted for deterministic ties. No tuning
  against probe. Probe labels validate the preregistered class-balance contract but
  are never passed to classifier fitting or prediction.
- Train leave-one-out refits standardization/centroids on the other31 each fold.
  Eight-class balanced majority/chance baseline is1/8. A low mean-feature score does
  not prove the encoder lacks spatial information; a high score is not LLM grounding.
- Seal private features/labels and predictions before aggregate accuracy. Report only
  aggregate counts/accuracies/hashes to Git; private data remain local.

## Resource/authentication boundaries

Default template disabled; separate registered execution requires explicit enabled
trial, exact config/source/plan/campaign hashes and approved scope in the current
standing campaign. No pretrained model, GPU forward, neural optimizer or raw image
load. Classical centroids are fitted on Train: do not misdescribe this as no fitting.
CUDA visibility empty and context uninitialized; one CPU thread, offline/no telemetry,
API credentials removed in child env. Watchdog120s, zero retries/overwrites.

Conservatively charge **one of the original eight1800s campaign reservations**, even
though GPU use is0; shared lock/ledger, no new budget or concurrency. Four GPU trials
already used4 slots. This audit would consume slot5, leaving3 slots for further
registered work. Its short CPU duration is separate from the conservative reservation.

Completion verifies hashes and aggregate arithmetic. It does **not** claim a separately
implemented classifier auditor, GPU replay or independent SOTA confirmation. Required
CI/audit merge gates remain unchanged. New branch/PR; no direct main merge.

## CPU tests

```bash
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
 /home/remote/anaconda3/envs/GFM/bin/python -m pytest -q \
 tests/test_audit_agrimoe_visual_features_v1.py
```

17 synthetic tests pass: known separability and chance baseline, no probe fitting,
per-fold Train-only counts, metadata/data/hash/group/type errors, nonfinite rejection,
seal-before-summary and no overwrite. These are not real-cache scores. Default
`--mode validate` reads only small metadata, not the bound pack or model weights.
