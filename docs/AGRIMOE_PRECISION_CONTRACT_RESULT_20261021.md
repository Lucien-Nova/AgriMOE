# Same-parent BF16/FP32 diagnostic: results

Runtime542932e/controllerba37242, registration SHA
`bc750b3ff5552c58a7d7acd05587da5c715289475dca9f4d4e2022e7e9f83125`.
Slot2/4 completed164.069s; peakTorch16366MiB (<20GiB). Zero updates/backwards.
CPU_AUDIT_PASS for seals/processor/receipt/dtype/unchanged-state/request integrity.
This does not imply the numeric agreement hypothesis passed.

| Precision | Checked steps | Raw top1 matches | Within registered tolerance | Maximum abs error |
|---|---:|---:|---:|---:|
| BF16 |60|60|12|0.5|
| FP32 |60|60|56|0.000371456|

All24 prefixes equal. Each precision12 Stage2/60generationLM/60replayLM.
Mean per-step max errors:.241911(BF16),.0000552615(FP32). FP32 greatly reduces
error but4/60 positions still fail1e-4+1e-5abs. Do not change thresholds after seeing
these results or claim the full pipeline is bug-free. All120 raw top1 decisions
agree; no reference-based performance metric or new checkpoint selection occurred.

Interpretation: arithmetic/shape effects are a plausible major contributor to this
bounded discrepancy, not proven unique cause. This finding does not explain the
entire answer collapse or show correct image grounding. Four consumed/parent-seen
Train-derived probes only; not independent validation or SOTA.

Next trainability hypothesis: under the same fixed full-answer supervision and
longer matched stream, compare visual bridge-only training to bridge+existing
language LoRA training, leaving backbone/router/expert weights frozen. The previous
residual pilot never trained the language-side LoRA. Extra trainable parameters and
compute must be disclosed, not claimed FLOP-matched. Keep original prompt/greedy,
final-checkpoint selection and correct/zero/wrong gate. This is a prospective new
trial, not permission to reuse the completed outputs or change evaluation settings.

New campaign2/4 slots reserved (14400/28800s),old ledger untouched. PR#10 staysDraft,
no model promotion or required-CI bypass. Private logits/IDs remain local.
