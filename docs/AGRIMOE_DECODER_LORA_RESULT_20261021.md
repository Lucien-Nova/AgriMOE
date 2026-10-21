# Decoder LoRA trainability: rejected Train64 pilot

Runtime `aad57adcabdb0cc87aaae0593e593150b3a43076`, controller
`4b72fea6d297a9e22a35d8df6ca1a44d4b4417d8`; config SHA
`d3178c1bad93f1f9f1bf1b25591b68c39c7a104704f816f07342aedc948e73a4`.
CPU_AUDIT_PASS; effect gate FAIL (all four checks). No promotion/merge/SOTA.

| Final condition | Macro-source F1 | EM | CDDM F1 | PlantExpert F1 |
|---|---:|---:|---:|---:|
| Parent correct | .412500 | .0625 | .825000 | 0 |
| Bridge control correct/zero/wrong (each) | .412500 | .0625 | .825000 | 0 |
| Bridge+LoRA candidate correct | .394318 | 0 | .788636 | 0 |
| Candidate zero/wrong (each) | .412500 | .0625 | .825000 | 0 |

Candidate correct F1 delta is -.018182 versus parent/control; CDDM source drops
.036364, beyond .02 protection. Correct-image grounding gate fails. Training loss
at first/last update: control9.216145/4.813653; candidate9.216145/.004180.
These endpoints use different training samples; they are not whole-epoch averages
or probe NLL. Low final training loss does not imply generalization or grounding.
Candidate LoRA changed; control LoRA unchanged. Full runtime frozen fingerprints
and independent CPU small-bank/optimizer/scorer checks passed; no full GPU replay.

256 updates/1024 backwards/1024 teacherLM/1136 Stage2/112 generations,
1479 generationLM; wall1102.908s, peak Torch6724MiB. Fixed final128 per arm,
64Train with eight passes and16consumed parent-seen Train-derived probes.
No Test/Native, independent confirmation, parameter/FLOP matching or SOTA claim.
Raw generations/references/checkpoints stay local under the registered output.

Slot3/4 reserves7200s, campaign21600/28800s reserved; no failure refunds.
Frozen-source isolated portable regression:4643passed,6original skips,
52historical-asset tests deselected,100.02s. Source-only archive and Python-open
guard recorded zero original-project opens; not OS/subprocess isolation.
GitHub portable-tests passed, required full unit-tests remains failed from missing
historical assets. Do not bypass/rename required checks or call complete CI green.

CPU-only supervised-token aggregation on the same64Train found32rows/source,
mean answer lengths including EOS7(CDDM)/3(PlantExpert), mean crop token fractions
1/7 and .6354167. No weights loaded/CUDA initialized. This alone does not prove
that template supervision explains failure; prior crop-only CE also failed.

## Post-execution correction (supersedes training interpretation)

**INVALID TRAIN TARGET CONTRACT**: see [critical corrigendum](AGRIMOE_TRAIN_TARGET_CORRIGENDUM_20261021.md). Original reports/evidence retained; no valid declared-objective effect claim or promotion.
