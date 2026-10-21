# Versioned Train-target contract repair (CPU verified, model execution disabled)

See [critical correction](AGRIMOE_TRAIN_TARGET_CORRIGENDUM_20261021.md). This is an
engineering-correctness PR, not a model-quality improvement or retroactive repair
of invalid experiments. Frozen v1 training/auditor scripts and raw evidence remain
unchanged. No shared qwen_bridge, archived hash/restorer, evaluation or CI edits.

## Minimal fix and guards

`agrimoe_training_targets_v1.training_batch` applies original `sanitize_sample`
exactly once to original supervised samples; preserves original answers, questions,
sample identity; checks zero concept mask and zero finite concept values. Rejects
inference sentinel targets. Generation still uses its original answer-blind input
path. Training never uses the historical inference-only `blind()` function.

Versioned `train_agrimoe_decoder_lora_v2` is the original intended bridge-only versus
bridge+LoRA experiment with this input correction. It checks original pack answers
against collated answers before Stage2 forward, then actual nonignored causal IDs
against original-tokenizer target+EOS before each LM forward. Same fixed answer
limit256 and contiguous target segment. Persistent optimizer/frozen guards remain.
Private per-micro sample-ID/token-ID receipts are jointly sealed, and independent
CPU audit reconstructs all1024 targets from original pinned64Train pack and pinned
local tokenizer, rather than trusting the runner's loss reports. No row receipts,
answers or weights enter Git. Evaluation/gate/final128/eight-pass policy unchanged.

CPU tests directly reproduce the defect using the actual historical blind function,
not a stand-in. They check answer/identity/question/concept tampering, EOS/token
alignment, contiguity, sentinel rejection, actual backward/128persistent updates
per arm, all1024 independently reconstructed receipts, and disabled execution.
CPU collation on existing approved64Train confirms old64/64 answers replaced,
fixed64/64 original answers preserved,64/64 inference-visible questions unchanged,
64/64 concept conditioning cleared;0weights/0model forwards/CUDAuninitialized.
This proves the collation guard on those rows, not real-model training success.

## Disabled draft and budget

`configs/development/agrimoe_decoder_lora_20261021_v2.json` and controller draft both
set execution_enabled=false,approved_by_user=false. Not added to approved trials;
current campaign remains closed at4/4,28800s reserved. The registered output does
not exist and no new model execution occurred. Metadata validation is CPU-only:

```bash
CUDA_VISIBLE_DEVICES='' /home/remote/anaconda3/envs/GFM/bin/python \
  -m scripts.train_agrimoe_decoder_lora_v2 --mode validate \
  --config configs/development/agrimoe_decoder_lora_20261021_v2.json
```

Before a real rerun: explicit new resource envelope, re-review/freeze registration,
new campaign approval binding, current least-occupied GPU preflight, and existing
single-worker/20GiB/startup-free constraints. No automatic retry or budget renewal.
No claim of measured F1 benefit, SOTA, independent confirmation, full-CI pass or
merge readiness. All original scoring/sealed Test/Native boundaries remain fixed.

## Final CPU regression

Frozen source6b57442:25focused tests passed;source-only isolated portable suite
4659passed,6original skipped,52historical-asset deselected,90.73s. Python-open guard
recorded0original-project opens (not OS/subprocess sandbox). This does not substitute
for required full CI or real-model validation. Engineering PR#13 staysDraft.
