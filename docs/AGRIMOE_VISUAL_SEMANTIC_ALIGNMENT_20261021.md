# Train-only visual-prefix semantic alignment: fourth prospective trial

## Hypothesis and negative evidence

Bridge+LoRA eight-pass full-answer CE reduced last-update Train loss to .00418,
but correct-image probe F1 fell .4125 -> .394318 and zero/wrong remained .4125.
Train order was already source-alternating, all16 accumulation windows had four
distinct source/entity pairs; source-block forgetting is not supported. Prior
crop-only CE and four-row paired-ranking scans did not establish grounding.
The next single factor is explicit visual-prefix alignment to frozen semantic
word embeddings, rather than more epochs/LR scans or modifying greedy decoding.
This hypothesis may fail: static word embeddings may be a poor semantic target,
pooled prefixes may be insufficient, and tiny Train may overfit.

## Fixed comparison

Both arms restore the same pinned parent with zero frozen cached residual and
activate the same91bridge+144existing LoRA tensors (5,478,681 elements). Frozen
backbone/MoE/router/word embeddings; no new trainable architecture parameters.
Same64Train original pack order, eight passes,128updates/arm,micro1/accum4,
AdamW1e-5,WD.01,betas(.9,.999),eps1e-8,clip1,seed20261021,BF16 eval-with-grad,
aux0/noise0/capacity2, no language checkpointing. Fixed final128, no interim probe
scoring, checkpoint choice, retry or extension. Same exposure/parameter counts;
auxiliary computation adds work, so not exact FLOP matching.

Control full-answer sample-balanced CE +0*alignment; candidate CE +.1*alignment.
Temperature .1 and weight .1 are fixed before execution, not searched. Both compute
auxiliary values to record the comparison; zero weight preserves original CE
exactly. No crop-token-only objective or wrong-image ranking training.

For each source, eight class names come exclusively from64Train metadata (four
Train rows/class). Tokenize each literal entity with the original pinned tokenizer,
without special tokens. Prototype = normalized mean of original frozen Qwen input
embedding rows; no optimizer, language forward, answer template or probe metadata
constructs targets. Auxiliary CE compares normalized masked mean of the complete
predicted visual prefix to the eight source prototypes, cosine/temperature. Source
and target class are *supervised Train loss* arguments only. They never enter the
collated Stage2 input, generation path, decoder logits, prompts, processors or
candidate restrictions. Labels/concepts are cleared by the original blind contract.
The module operates on existing prefix tokens, with no prefix-slot additions.

## Sealing, independent audit and bounds

Original16consumed parent-seen Train-derived probes, parent correct16 and each
final arm correct/zero/wrong16 =>112 original native greedy generations. Original
min2/max96,batch1,prompts,repair,repetition processor/scorer/wrong-donor policy.
256updates/1024backwards/1024teacherLM/1136Stage2; genLM<=10752. Token embedding
lookups add no counted LM/Stage2 forwards. Fixed pilot gate remains macro-source
F1>=both parent/control+.02,EMnotlower,no source drop>.02,correct>=zero/wrong+.02.
No new Dev/Test/Native, independent confirmation, SOTA or automatic promotion.

Joint seal includes checkpoints/optimizer states/request trace/raw generations,
references plus private semantic specification/prototypes and1024loss components.
Independent CPU audit re-tokenizes Train metadata and rebuilds exact prototypes
from hash-pinned original safetensor embedding rows (CPU slices only, no model
forward). Reconstructs CE+.1aux/CE+0aux from per-micro components against optimizer
loss reports. Also independent fixed generation scoring, gate, persistent128steps,
small-bank frozen-value checks and budget/receipt checks. Full base invariance
still relies on runtime fingerprints, not independent GPU replay. Raw evidence
and target class/token tables stay local; only reviewed aggregates go to Git.

Final slot4/4 of explicitly approved4x7200s campaign,28800s total reservations;
shared least-occupied authorized GPU pinned by UUID,20GiB allocator,startupfree
>=24000MiB,single worker,zero automatic retries,no refunds. Required CI remains
required; portable pass does not substitute for missing historical full-CI assets.

## Post-execution correction (supersedes training interpretation)

**INVALID TRAIN TARGET CONTRACT**: see [critical corrigendum](AGRIMOE_TRAIN_TARGET_CORRIGENDUM_20261021.md). Original reports/evidence retained; no valid declared-objective effect claim or promotion.
