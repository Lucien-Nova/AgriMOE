# CI asset existence inventory — 2026-10-20

Scope: existence/type checks only for first missing dependencies exposed by the isolated
`456d935` full-suite log and the four calibration-selection bindings in tracked locks.
This is not a transitive inventory or a historical audit pass. No prediction, reference,
label, cache, image, checkpoint or archive content was opened by this inventory.
Paths are relative to the target repository root; `../` denotes known external locations.

Checked 28 distinct paths: 26 present, 2 missing.

| Referenced path | Observed type |
|---|---|
| `logs/w35_role_clip_monitor_outputs_20260910_v1/terminal_audit.log` | file |
| `logs/w35_role_clip_monitor_outputs_20260910_v1/terminal_audit_v2.log` | file |
| `outputs/agrimoe_task_retention_20261014_v1/completion_audit.json` | file |
| `outputs/external_formal_test_metrics_interim_20260914_v1` | directory |
| `outputs/external_formal_test_metrics_readable_20260914_v2` | directory |
| `outputs/external_formal_test_metrics_readable_20260914_v2/analysis.json` | file |
| `outputs/external_formal_test_metrics_readable_20260915_v3` | directory |
| `outputs/external_formal_test_metrics_readable_20260915_v3/analysis.json` | file |
| `outputs/external_llava_seed12_resume_gpu4_20260914_v4/predictions.jsonl` | file |
| `outputs/formal_comparisons_v1/external_upper/agrillava_u0_seed20260891_calibration_v1/checkpoint_selection.json` | file |
| `outputs/formal_comparisons_v1/external_upper/rs_llava_u0_seed20260891_calibration_v1/checkpoint_selection.json` | file |
| `outputs/formal_comparisons_v1/track_b/llava_unified_tuning_seed20260891_calibration_v1/checkpoint_selection.json` | file |
| `outputs/formal_comparisons_v1/track_b/qwen_unified_tuning_seed20260891_calibration_v1/checkpoint_selection.json` | file |
| `outputs/uft_r2s_w35_answer_mode_development_eval_v1/result.json` | file |
| `outputs/w35_accum32_horizon128_generation4_choice1_consistency_gpu5_20260914_v1/result.json` | file |
| `outputs/w35_accum32_horizon128_generation_choice_consistency_gpu2_20260914_v1/result.json` | file |
| `outputs/w35_accum32_horizon128_generation_weight_gpu5_20260911_v1/result.json` | file |
| `outputs/w35_accum32_horizon128_gpu2_20260911_v1/result.json` | file |
| `outputs/w35_accum32_horizon128_half_delta_20260911_v2/output_proposal.json` | file |
| `outputs/w35_accum32_horizon128_monitor_outputs_gpu5_20260911_v2/completion.json` | file |
| `outputs/w35_accum32_horizon128_three_eighths_delta_20260911_v1/output_proposal.json` | file |
| `outputs/w35_role_clip_gpu2_20260910_v2/result.json` | file |
| `outputs/w35_summary_lr_gpu2_20260911_v2/result.json` | file |
| `实验方案/AgriMoE_UFT-R2-S_W24_v7非Test端到端效率预注册协议_v1.json` | missing |
| `../models/baselines/runtime_dependencies/nltk_data/corpora/wordnet.zip` | file |
| `../实验方案/AgriMoE_Qwen2.5-VL-7B_Scale3072完整Development预注册协议_v1.json` | file |
| `../实验方案/AgriMoE_UFT-R2-S_W34_W28未消费Retained正式评测预注册协议_v5.json` | file |
| `../../实验方案/AgriMoE_UFT-R2-S_W34_W28未消费Retained正式评测预注册协议_v5.json` | missing |

## Known adjacent protocol locations

These are existence-only observations, not permission to rewrite frozen paths or hashes.
- `实验方案/AgriMoE_UFT-R2-S_W24_v7非Test端到端效率预注册协议_v1.json`: existing adjacent file at `../实验方案/AgriMoE_UFT-R2-S_W24_v7非Test端到端效率预注册协议_v1.json`.
- `../../实验方案/AgriMoE_UFT-R2-S_W34_W28未消费Retained正式评测预注册协议_v5.json`: existing adjacent file at `../实验方案/AgriMoE_UFT-R2-S_W34_W28未消费Retained正式评测预注册协议_v5.json`.

## Separately approved metadata checks

- The two original frozen training-lock metadata tests passed locally (**2 passed**).
- They validate tracked locks/configs and calibration-selection metadata with their existing hashes.
- No model/checkpoint load, GPU execution, sealed Test/Native content access, or scoring occurred.
- Other historical tests were not executed against server assets. In particular, report source
  binding tests may read/hash predictions; replay/CPU-pack tests can deserialize tensors.
  They remain outside the approved metadata-only execution scope.

## Decision

Keep PR #1 draft/unmerged. Portable tests and metadata checks do not replace the remaining
required asset audits. No self-hosted runner or private-asset upload was configured.

## Isolation limitation discovered by remote CI

The existence-only inventory above did not open image content. However, remote CI
subsequently exposed two unrelated unit tests with an absolute server image path.
The earlier local full/source-copy runs did read/decode that image despite having
copied no assets. Thus those runs must not be characterized as fully asset-isolated.
The tests now use a generated truncated PNG; no real image is needed
for subsequent validation. No image was displayed/uploaded and no labels or predictions
were read by those two tests. See `docs/CI_PORTABILITY_20261019.md` for the correction.
