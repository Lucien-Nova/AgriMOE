# Decoder-LoRA trainability: prospective matched Train64 experiment

## Hypothesis and prior boundaries

The mean-visual residual pilot learned bridge weights and reduced teacher CE but
left native greedy outputs identical across parent/control/candidate. Slot1 showed
images affect logits. Slot2 greatly reduced same-history cache errors inFP32 but
4/60 positions still missed tolerance;all120 raw argmaxes agreed. Do not claim a
unique cause or bug-free pipeline. This trial tests a different factor: training
existing language LoRA rather than leaving the decoder adaptation fixed.

It is not a repetition of old four-row paired-loss scans or pure crop-token CE.
Full original answers and sample-balanced CE are preserved. No input label, crop
candidate list, answer annotation, prompt or decoding change is introduced.

## Fixed fair comparison and disclosed differences

Both arms restore the same parent and fixed-zero residual, with the same64Train
stream in original pack order,8passes,512exposures/arm,128updates/arm, micro1 and
accumulation4. Same seed20261021,AdamW1e-5/WD.01/betas(.9,.999)/eps1e-8/clip1,
BF16 eval-with-grad/noise0/capacity2/aux0; no language checkpointing. Final128 only,
no intermediate probe scores/checkpoint selection or extension after observing loss.

Control activates pinned91bridge parameter tensors(1792281elements). Candidate
activates the same bridge plus pinned144existing language LoRA tensors
(5478681elements total). Backbone/MoE/router/fixed-zero residual remain frozen.
Same exposure/update count is **not** parameter/FLOP matching; candidate compute
and active count disclosed. No new model architecture or base checkpoint.

## Evidence, evaluation and gate

64Train/16consumed Train-derived parent-seen probes in the exact existing pack.
No Test/Native or independent-confirmation claim. Parent correct16generations;
final control/candidate each correct/zero/wrong16 =>112native greedy requests,
max96/min2/batch1/original prompt,repair,processor and generation metadata.
Total256updates/1024backwards/1024teacherLM/1136Stage2 and<=10752generationLM calls.
Wrong-image donor remains first lexicographic same-source/different-entity probe.

Optimizer whitelist/finite/frozen-version checks and persistent per-parameter step
checks each update; before/after full frozen fingerprints and full initial identity.
Small checkpoints plus optimizer states, per-step reports, all raw predictions,
references and request trace sealed jointly before any pilot scoring.

Unchanged pilot gate: candidate macro-source TokenF1>=both parent/control+.02;
EMnotlower;no source drop>.02;correctF1>=zero/wrong+.02. All tradeoffs retained.
Independent CPU scorer recomputes F1/EM/gate, verifies pinned refs, exact request
order/budget, persistent step reports/states, whitelist, small-bank frozen values,
active deltas and reservation/seals. Full frozen-base invariant relies on runtime
fingerprints, not an independent GPU replay. Synthetic CPU tests exercise real
backwards/128persistent updates per arm,full scoring/checkpoint audit and tampering.

Any gate result is an exploratory consumed-Train pilot, **never** SOTA/model
promotion. Broader task protection, fair strong baselines, seeds and independent
validation remain required before official promotion. Required full CI not bypassed.

New campaign slot3/4 reserves full7200s including control/candidate/loading/failures;
20GiB allocator/>=24000MiB startup free/shared pinned GPU/single worker/no automatic
retries. New independent output; old ledgers/checkpoints untouched. Raw rows,
weights,optimizer states and references stay local, only reviewed aggregates in PR.

Entrypoint `python -m scripts.train_agrimoe_decoder_lora_v1` with metadata-only
validate,explicit config SHA/device UUID forrun,privateworker and CPU-onlyaudit.
Registration `configs/development/agrimoe_decoder_lora_20261021_v1.json`.
