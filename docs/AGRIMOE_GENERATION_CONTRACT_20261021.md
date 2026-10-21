# Real checkpoint generation contract: prospective diagnostic

## Authorization and scientific question

User approved four new trials, each <=7200 seconds, total <=28800 seconds.
New campaign `research_campaign_20261021_v1`; old8/8 ledger stays sealed. Single
shared GPU, allocator20GiB, startup free>=24000MiB, zero automatic retries. Reserve
all7200seconds per launched model trial, including failures; no refunds. Synthetic
CPU tests and no-model CPU audits do not reserve a model execution trial in this
new envelope. Every future real experiment needs its own frozen registration.

Prior residual Train64 pilot learned nonzero weights/reduced teacher CE without
changing native greedy outputs. Random tiny CPU tests found no generic cache or
bridge-prefix mismatch, but do not validate the real checkpoint/BF16/MoE/tokenizer.
This trial asks whether actual raw generation logits agree with full uncached
replay at the **same generated histories**, not at reference-token histories.

## Fixed design

- Exact prior pack64Train/16consumed Train-derived probes; parent may have seen all.
  Select first2 metadata rows per source in original order, not scores: four total.
- Parent (including zero residual), prior final16-step control and candidate.
  Restore exact hash-bound trainable state over the same base; verify copies.
- Correct, zero visual, wrong visual. Wrong donor is lexicographically smallest
  same-source/different-entity existing probe, as in previous pilot.
- No optimizer, updates or backward. Native original prompt, task formatting,
  processor, min2/max96 greedy, batch1, same eval/noise/cap/aux contract. No sampling.
- One actual bridge.generate per arm/condition/row:36 Stage2 and36 requests,
  <=3456 generation LM calls. Diagnostic return flags only retain raw and processed
  logits; sequences are returned to bridge's original decoding without alteration.
- Teacher-packing branch reconstructs the same prefix (answers appended only
  afterwards). Compare prefix/mask equality and ignored prefix labels. Re-enter
  the exact original semantic route, replay the first min(8,generated length)
  positions from full prefix+generated history, `use_cache=False`, explicit
  mask-derived positions: <=288 additional LM calls, no extra Stage2 forward.
- BF16 CUDA autocast, fixed seed20261021. Tolerance |gen-teacher|<=.125+.01|teacher|
  per logit, with raw maximum errors and raw top1 agreement separately reported.
  Tolerance is a diagnostic criterion, not an accuracy/quality gate. Exact fixed
  processed-score masks and greedy selections independently checked on CPU.
- Whole-model before/after fingerprints and runtime controls must be unchanged.
  All evidence sealed before CPU analysis. Source/model/input/plan hashes and both
  commits recorded before worker execution; inherited locks exclude old/new workers.

## Evidence and interpretation

Private full logits/token IDs stay local in `outputs/`; no raw references, strings,
weights or logits go to Git. CPU audit checks seals, request order/counts, fixed
processors, choices, independent logit differences, unchanged-state reports and
launcher reservation/receipt. It does not replay the full base model independently.

A matching contract weakens the specific cache/input mismatch hypothesis for this
bounded scope; it cannot establish correct grounding, generalization, a unique
root cause or SOTA. Divergence is a diagnostic finding, never a model improvement.
No model promotion from this trial, and no merge while required CI remains failed.

Entrypoint: `python -m scripts.diagnose_agrimoe_generation_contract_v1` with modes
`validate` (metadata only), `run` (explicit config SHA/UUID and committed sources),
private `worker`, and `audit` (CPU-only, no model replay). Fixed config:
`configs/development/agrimoe_generation_contract_20261021_v1.json`.
