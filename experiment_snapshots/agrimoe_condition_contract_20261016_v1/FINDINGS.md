# AgriMoE concrete input-contract findings / 20261016

## Confirmed discrepancy, not yet a validated accuracy repair
The current tuning parent was trained on samples carrying true crop/disease
concept labels. The raw Train collator forwards them to Query-Former and the MoE
context, whereas inference sanitize_sample removes them. On the four fixed Train
examples, training-style inputs have 32 valid queries; blind inference has 24.

Evidence paths:
- configs/stage2/concept_query.json: concept conditioning enabled, 24 base + 8 concept.
- scripts/tune_agrimoe_regularizer_lifecycle_v1.py:289-291: raw Train collator -> model.
- scripts/run_agrimoe_track_b.py:382-391: raw training loader -> model.
- agrimoe/models/query_former/semantic.py:100-109: observed target labels -> concept embedding.
- agrimoe/models/query_former/stage2_model.py:128-148: concept embedding -> dynamic queries.
- agrimoe/models/moe/semantic_revision2.py:102-109: labels also enter semantic conditioning.
- scripts/agrimoe_development_repair.py:44-59: inference clears concept labels.

## Actual controlled CPU interventions (four Train, parent FP32)
Same questions and sample identity, no LM forwards and no optimization.
- Swap image only, keep concepts: mean prefix relative L2 = 0.023438402 (2.3438%).
- Keep image, swap same-source concept labels: 0.108951448 (10.8951%).
- Label intervention / image intervention = 4.6484x.
- Shared 24 base slots also change when GT concept slots are removed; this is not
  merely a bookkeeping difference in padded sequence length.
These are causal interventions on prefix representations, NOT causal estimates
of EM/F1 changes and NOT an independent validation set. They establish an input
contract defect and a usable label shortcut, not its exclusive responsibility
for all model errors.

## Separate projector observation: not a proven accuracy bug
Wrong-image mean relative L2 through the projector:
- input: 69.58728%
- input_layernorm: 69.62527%
- linear_1: 71.65919%
- gelu: 67.47547%
- linear_2: 61.00207%
- after_modality_add: 12.50722%
- after_type_add: 9.47889%
- output_norm: 9.42766%

The largest relative-contrast drop is after adding the modality embedding, not
the input LayerNorm. Constant embeddings and normalization change this metric;
this is NOT proof that class information is destroyed. Prior sealed 64/16
Train-probe diagnostics could read CDDM classes from the decoder prefix (7/8).
Do not arbitrarily remove modality embeddings based on these four examples.

## Minimal opt-in repair prepared, not installed or performance-validated
label_blind_contract.py supplies LabelBlindCollator and assert_label_blind:
- same preprocessing on original samples for Train and inference;
- true concept masks AND values cannot enter Query-Former or routing;
- answers are retained for ordinary language teacher-forcing supervision;
- images, sample/pair identities, tasks and question embeddings are retained.
Use with auxiliary concept loss disabled; future concept supervision must be
separate from conditioning inputs. Do not stack it on already formatted inputs.
No frozen script, checkpoint or formal protocol was changed. Merely dropping
labels at inference cannot undo a parent already trained with the shortcut.
A new registered matched training comparison is required to validate EM/F1 and
correct-vs-zero/wrong-image margins before calling this a performance repair.

## Verification and remaining uncertainty
- 36 new CPU Stage2 sample forwards, 0 new LM/GPU forwards, 0 training updates.
- 188 independent raw-tensor metric comparisons and measurement seals passed.
- 11 CPU unit/regression tests passed.
- Stage1/DOFA/sourcepack expected SHA verified and original image paths matched.
- Stage1 pixel re-encoding remains UNVERIFIED: the two CPU replay setup attempts
  stopped before model construction (temporary-file then subprocess guard).
  No cache mismatch or Stage1 checkpoint incompatibility was observed/proven.
- Formal aggregate and Native400 hashes unchanged; no Native references read.
