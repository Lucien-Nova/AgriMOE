# Paired visual-condition probe: implementation and source audit

## Status and purpose

`scripts/agrimoe_visual_condition_probe_v1.py` is a measurement component, **not** an
executable training/GPU runner. No real sample, model weight or historical prediction
was loaded to implement/test it. The campaign resource envelope is still unconfirmed;
this component does not enable execution or modify the completed v3 registration.

The research question is whether visual information, prefix insertion and update
instability are being conflated. It is not another hyperparameter sweep or a claim
that prefix removal will improve the model. Source evidence:

- Historical `outputs/agrimoe_species_pair_alignment_20261019_v1/run_pair.py`,
  `matrix_forward`, calls `model._prepare_visual_prefix` before constructing LM inputs.
  The existing `without_visual_prefix()` context therefore applies to this path.
- The same function calls `model.moe_controller.route` with `pooled_query`,
  `_decoder_visual_summary` and `_decoder_expert_features`. Removing prefix slots
  alone does not prove that these visual side channels were removed.
- `agrimoe/models/language/qwen_bridge.py` provides the prefix context and optional
  decoder adapters. `_language_inputs` can retain native vision boundary markers
  when `use_vision_boundaries` is enabled, even when no visual slots remain.
- `agrimoe/models/moe/qwen.py` constructs a router context using detached visual
  summaries; detaching prevents gradients, not information transfer. The exact
  installed router variant/scales must be audited separately for a real run.

The historical source was inspected read-only; no frozen source, evaluation settings,
registration, checkpoint or output was changed.

## Fixed measurement contract

`collect_conditions(model, evaluate, atol=1e-5, rtol=1e-5)` calls the supplied callback
five times, in this fixed order:

| Measurement | Callback view | Prefix suppression |
|---|---|---|
| `correct` | `correct` | false |
| `correct_replay` | `correct` | false |
| `zero_visual` | `zero_visual` | false |
| `wrong_visual` | `wrong_visual` | false |
| `no_prefix` | `correct` | true, scoped to this callback |

Each callback must return two rows of the form `{"matrix": [[a,b],[c,d]]}`,
representing the same two registered image/answer pairs. Values must be finite,
nonnegative real crop-token NLLs, not booleans. Rows are copied immediately so
subsequent callback mutations cannot alter the baseline.

Every replay cell, including off-diagonals, must obey
`abs(replay - correct) <= atol + rtol * abs(correct)`. A failed replay stops after
the second callback, before any other condition. Tolerance overflow fails closed.
The prefix flag starts false, is checked at condition boundaries, and is restored
on exceptions. Installed controller/decoder-adapter object identities cannot change
between conditions. Parameter values and controller internals are **not** fingerprinted
by this helper: that remains the outer runner/auditor's responsibility.

Collection returns measurements and audit metadata only; it does not call the summary
function. The outer runner must seal those measurements before explicitly calling
`summarize_conditions`, which independently validates all five measurements and recomputes
sample-balanced diagonal crop CE, per-pair CE and alternative-minus-correct differences.
This separate pure recomputation interface is not an independently implemented auditor;
the outer audit must still independently verify counts, provenance, state and summaries.
Positive differences mean lower correct-image NLL, but there is no automatic effect,
promotion or SOTA gate. The result always identifies `no_prefix` as **prefix ablation
only**, never verified model-wide text-only. Presence of the known visual side channels
is recorded; recording presence is not proof that they are active or disabled.

The no-prefix sequence length/positions differ, and remaining visual side channels
may still depend on the image. Compare it as a separately interpreted ablation, not
an equal-length control or proof that the entire image pathway is unnecessary.

## What is still needed before model execution

The outer runner must be newly registered and reviewed; do not pass the campaign
JSON or this module to the old single-step runner. It must provide:

1. Explicit campaign resource/data authorization and one new immutable output ID.
2. Verified source/asset hashes, parent, exact Train identities, matching questions,
   label-blind conditioning, RNG/mode policy and frozen-state fingerprints.
3. Actual operation counters in the existing pair/LM functions, plus a GPU process-group
   watchdog, memory/free-space checks, global campaign accounting and no automatic retry.
4. Correct `torch.no_grad`/autocast handling and independent restores if comparing arms.
5. Full artifact sealing before summary, an independent CPU audit, and no formal promotion.

For the historical two-pair callback, each condition logically entails 4 Stage2
sample forwards and 8 teacher-forced LM sample forwards. Five conditions would imply
20/40 callback forwards and zero updates/generations. These are **derived callback
counts**, not measured totals or a complete approved runtime budget; inspect setup
and any additional model work before freezing a real registration.

A new multi-update training extension is also not implemented by this helper. It must
not reuse the old one-step counts or masquerade as an authorized run. Lower NLL on
these repeatedly consumed four Train examples would remain diagnostic evidence only.

## CPU verification

Command (project root):

```bash
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
 /home/remote/anaconda3/envs/GFM/bin/python -m pytest -q \
 tests/test_agrimoe_visual_condition_probe_v1.py \
 tests/test_r2s_vision_boundaries.py \
 tests/test_diagnose_agrimoe_update_stability_v1.py
```

After the seal-ordering review, focused result: **73 passed**, including 32 new helper
tests. Covered: fixed condition order, actual bridge context integration, no-prefix-only scope, early per-cell replay
failure, callback-alias protection, bad shapes/fields/types/finite values, large-number
handling, per-pair summaries, unchanged side-channel identities, and exception restoration.
A separate regression prevents collection from calling summary before the outer seal.
Ruff checks pass for the new module/tests. This is synthetic CPU evidence, not a GPU
run, real-data score, complete CI pass or benchmark/SOTA result.

The isolated source-only portable regression (existing GFM environment, with the new
module/test overlaid) passed **4,488 tests / 6 existing skips / 52 explicit historical
deselections**, in 84.12 seconds. A supplementary Python open-event guard against the
original server research directory observed zero attempted opens. This is not an
OS/subprocess sandbox or a fresh dependency-install verification. The default complete
CI job is unchanged; the remaining historical audits are not declared passed.

### Seal-ordering review

The initial helper revision returned a derived summary directly from collection. This
was corrected before any real-data execution: only the explicit post-seal summary
function computes aggregate effects. The earlier 4,488-test isolated pass above
precedes this correction and its additional regression; it is not claimed as a rerun
for the revised source. No real experiment or historical result was changed.

After the correction, the same isolated portable check was rerun with the original
server-directory Python open guard: **4,489 passed / 6 existing skips / 52 historical
deselections**, in 78.50 seconds, with zero blocked open attempts and exit 0. The
initial `045a74a` remote portable job passed; the revised commit's remote result must
still be checked separately. Neither run verifies the required historical assets.
