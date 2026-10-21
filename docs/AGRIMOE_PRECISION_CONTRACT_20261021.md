# Same-parent precision contract diagnostic (new campaign slot2)

No training/quality-selection claim. Prior slot1 found identical raw argmaxes but
large BF16 cache-vs-full-replay logit errors; its prospective audit failed and
post-hoc supplement was explicitly retained. This experiment is not a same-ID retry.

## Fixed single factor and data

Same hash-bound parent+zero residual, first2/source in the original consumed16probe
metadata (four total), correct/zero/wrong images and original donor rule. Original
prompt/task formatting, min2/max96 greedy, first-token rule and pinned repetition
penalty1.05. Existing language BF16 + CUDA BF16 autocast first, then same represented
weights cast to FP32 + no autocast. Disable TF32 for both, one CPU thread for both.
Different floating-point arithmetic is the diagnostic intervention, not a proposed
new benchmark decoding policy. No Test/Native, new data, optimizer or backwards.

24 Stage2/24 generation requests, <=2304 generation LM calls; first min(8,length)
positions replayed with full generated history and exact route, <=192 teacher LM
calls. Model state fingerprints unchanged within each precision. FP32 dtype recorded.

## Prospective criteria and audit

- BF16 per-logit threshold: .125+.01|teacher| (same as prior, errors not hidden).
- FP32 per-logit threshold:1e-4+1e-5|teacher|. Report all-step count, maximum/mean step
  max error, raw argmax matches and exact prefix equality separately for each.
- Fixed repetition penalty reconstructed from generated history; exact score masks
  and greedy IDs, finite-score tolerance2e-6+2e-7|score| preregistered for GPU/CPU
  float32 arithmetic. Verify generation metadata hash before using this rule.
- Seal all outputs before independent CPU arithmetic audit. Audit success means
  evidence integrity/protocol checks, not that the FP32 agreement hypothesis passes.

Inference-only slot<=7200s,20GiB allocator,>=24000MiB startup free, shared GPU pinned
before startup, single worker holding inherited campaign locks, no automatic retry.
New ledger permits4slots/28800s; each launched trial charged full7200s including
failure. Historical8/8 ledger is untouched. Raw logits/token IDs stay private.

Entrypoint `python -m scripts.diagnose_agrimoe_precision_contract_v1`, metadata-only
`--mode validate`, explicit SHA/UUID for `run`, private `worker`, CPU-only `audit`.
Registration `configs/development/agrimoe_precision_contract_20261021_v1.json`.

Result can motivate a numerical-contract investigation or training study; it alone
cannot prove generalization, useful grounding, absence of other bugs, or SOTA. No
promotion/merge without the separate model-quality and all required CI gates.
