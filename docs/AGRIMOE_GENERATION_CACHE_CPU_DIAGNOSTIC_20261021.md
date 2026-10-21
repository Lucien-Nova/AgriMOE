# Generation cache contract: synthetic CPU diagnostic

## Question and bounded evidence

The audited Train64 residual pilot reduced teacher-forced CE but did not change
rowwise greedy generations. One possible implementation explanation was that
`inputs_embeds` or the PEFT cached decode path discarded the visual prefix.
This document tests that generic interface hypothesis, not the trained checkpoint.
No pretrained weights, research pack, reference, image, or GPU was used.

Environment: existing GFM Python; Transformers 4.54.1, PEFT 0.16.0.
`GenerationMixin.generate` explicitly sets `generation_config.use_cache = True`
for decoder-only `inputs_embeds`. Consequently the shared bridge's
`language_model.config.use_cache = False` is not proof of uncached generation.
The shared bridge source and fixed generation settings were not modified.

## Reproducible check

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
 /home/remote/anaconda3/envs/GFM/bin/python -m pytest -q \
 tests/test_qwen_inputs_embeds_cache_contract_v1.py
```

Result: **2 passed**, ordinary and internally masked prefix, seed731, float32 CPU.
Each case constructs a random tiny Qwen2 and active random LoRA adapter; three
synthetic visual embeddings plus three prompt embeddings generate three tokens.

- A base-forward hook observes the complete embedded prefix on the first call,
  then one-token cached calls; all three calls use caching even though the model
  config remains `use_cache=False`.
- Every raw generation logit vector matches an independent full-prefix, uncached
  teacher forward with mask-derived positions and the generated token history
  (`rtol=1e-4`, `atol=1e-6`). The greedy choices also match.
- Changing a valid prefix embedding changes logits at every generated step.
- Changing the masked prefix embedding does not change logits within tolerance.

The test uses no tokenizer, task repair/logits processor, Stage2, BF16, trained
checkpoint, or actual 24-query research prefix. It does not establish that the
complete AgriMoE inference pipeline is bug-free, nor that the real model uses its
images meaningfully. It supplies no accuracy, generalization or SOTA evidence.
It does not justify changing the frozen prompt, cache policy or scorer.

## Next discriminating studies (not authorized to execute)

The current eight-slot campaign remains exhausted. These are prospective design
questions, not registrations or inherited permission:

1. First, register a small final-checkpoint diagnostic of the *actual* bridge:
   compare teacher next-token logits at the exact generated history against raw
   generation logits, before fixed processors, for correct/zero/wrong conditions.
   Keep the same inputs, prompt and generation contract; include parent/control,
   seal all outputs before aggregate analysis, and count all forwards/resources.
   Do not read Test/Native or use this for checkpoint selection.
2. If the actual contract agrees, quantify correct-entity versus generated-token
   probabilities/first divergence on the already consumed diagnostic pack. This
   distinguishes probability improvement below a greedy boundary from evidence
   of an implementation mismatch. Teacher full-answer CE alone cannot distinguish
   crop identification from frequent answer-template learning.
3. Only then preregister one substantive training/representation hypothesis, with
   a fair control and explicit optimizer/exposure/compute differences, rather than
   rescan failed four-row objective weights. Larger independent evaluation needs
   a separately fixed benchmark, strong comparable baselines and authorized data.

All require new explicit resource authorization if real model execution is needed.
Failures and the CPU-audited negative pilot remain preserved in PR #8; no promotion
or automatic merge is justified by these synthetic tests.
