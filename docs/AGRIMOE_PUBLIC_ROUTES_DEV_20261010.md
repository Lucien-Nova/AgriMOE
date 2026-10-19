# AgriMoE public routes development pilot（2026-10-10）

## 当前交付状态

本旁路只新增：

- `scripts/tune_agrimoe_public_routes_dev.py`
- `tests/test_tune_agrimoe_public_routes_dev.py`
- 本文档

本轮没有运行 GPU、没有构建 Qwen/AgriMoE 模型、没有 forward/backward、没有训练、没有 calibration forward，也没有读取正式 Test predictions/references 或 PlantDoc400 原始 references。没有创建新的 registration JSON、output 或 checkpoint。两个 wait 超时不是实验终态；本交付也不包含任何结果声明。

## 设计边界

这是 **common-parent continuation**，不是 cold-start trainedDense 对照：

- parent 固定为 `seed=20260911` 的正式 epoch1 common MoE bridge-alignment 参数；
- 所有 arm 先通过既有 warmup API 精确 restore parent trainable tensors，AdamW 重新初始化且不恢复 moments；
- 三臂固定同一有序 4096 Train exposures、同一 256 calibration cohort、`micro_batch=4`、`accumulation=32`、32 updates；
- `bridge=1e-5`、`lora=1e-5`、有 MoE 时 `moe=1e-4`，global grad clip=1；
- 三臂 routing noise 均为 0，global progress 使用 parent continuation 的 `188/751` 到 `219/751`；
- 训练/校准数据先调用真实 `scripts.agrimoe_development_repair.sanitize_sample(format_question=False)`，只保留 `task_id/task_description`。问题、答案和 Stage2 visual/text features 不改写；concept/crop/disease 等语义字段不进入 router；RGB modality 固定为 id `0`，不做隐式重编码。

### 三臂

1. **dense**：restore 后检查实际 Revision2 层，直接以 `layer.shared_expert` 替换 decoder `mlp`，然后 `model.moe_controller=None`。这不是推理时关闭 route：wrapped MoE、router、condition encoder、specialists 和 auxiliary MoE 路径都必须从模型参数/forward 路径中消失；任何 topology 不一致立即 fail-closed。只保留 bridge/LoRA trainable，并记录与 MoE arm 的参数量差异。
2. **token_moe**：保留真实 Revision2 MoE，显式 `semantic_progress=0`、concept/modality semantic branch 禁用、noise=0；token router/specialist 仍是实际 MoE arm 的可训练部分。
3. **public_semantic_moe**：保留真实 Revision2 MoE，只公开 task+visual route；concept condition 禁用，modality branch 禁用但固定记录 RGB；第 1 update 为 semantic progress 0，第 8 update 为 1，随后保持 1。global progress 仍保持 `0.250..0.292`，不会伪装成 formal semantic schedule。

`macro_dataset_task_token_f1` 是本 pilot 自己在 sanitized 256 calibration cohort 上按 dataset×task 聚合的 token-F1 screening proxy；不会复用既有 warmup 的完整 semantic-input control 分数。不会保存 raw predictions/references。

## 复用与尚待主 agent 验证的安全 API

脚本只在真实 `run` 中延迟导入并复用：

- warmup 的 `select_data` / `id_digest`；
- `load_epoch1` 的 epoch1 schema/finite 检查；
- `run_agrimoe_track_b.build_model`、`_parameter_groups`、`_set_phase`；
- 原有 objective、`TaskBatchSampler` 和 answer token-F1 API；
- v2 的 `normalized_gpu_uuid`，用于 PyTorch 裸 UUID 到 `GPU-<UUID>` 的规范化。

仍需主 agent 在真实环境执行的验证：

- 新 registration 的实际 input/source/Qwen SHA、ordered Train/calibration ID hash 与 parent checkpoint SHA；
- 实际 cache 的 sanitized RGB cohort 是否全部 modality id=0；不满足即拒绝，而不是重编码；
- 真实 model restore 后三层 topology、shared FFN 参数值映射、dense 无 MoE 参数/auxiliary 梯度；
- token/public arm 的 MoE role gradient/update 审计和参数量记录；
- GPU2 shared-resource manifest、co-owner PID/restart 规则及 `CUDA_VISIBLE_DEVICES=GPU-<UUID>`；本脚本不实现第二套 exclusive mode，也不绑定永久 GPU index；
- 三臂真实 32×128 exposures 和 sanitized calibration forward。

## 建议开发筛查门槛

只用于开发筛查，不 promote、不声称 SOTA：

- public semantic macro-F1 相对 dense **和** token_moe 均至少 `+0.02`；
- 每个 dataset×task 的 taskwise delta 相对两套 control 均不低于 `-0.02`；
- 所有门槛都不产生 formal improvement claim，任何 promote 必须另行注册。

## 主 agent 后续真实 CLI 模板

下面只是待主 agent review/register/run 的模板，placeholder 不是已注册值：

```bash
cd /home/remote/lichen/code/AgriMoE/AgriMoE

python scripts/tune_agrimoe_public_routes_dev.py \
  --mode validate \
  --verify-data \
  --config /home/remote/lichen/code/AgriMoE/AgriMoE/configs/development/agrimoe_public_routes_dev_<ordered-id>.json \
  --config-sha256 <CONFIG_SHA256> \
  --output-dir /home/remote/lichen/code/AgriMoE/AgriMoE/outputs/agrimoe_public_routes_dev_<ordered-id> \
  --gpu-uuid GPU-<FULL-CUUUID>
```

真实运行必须在主 agent 的 GPU2 shared-resource manifest/co-owner wrapper 已验证后执行：

```bash
CUDA_VISIBLE_DEVICES=GPU-<FULL-CUUUID> \
python scripts/tune_agrimoe_public_routes_dev.py \
  --mode run \
  --config /home/remote/lichen/code/AgriMoE/AgriMoE/configs/development/agrimoe_public_routes_dev_<ordered-id>.json \
  --config-sha256 <CONFIG_SHA256> \
  --output-dir /home/remote/lichen/code/AgriMoE/AgriMoE/outputs/agrimoe_public_routes_dev_<ordered-id> \
  --gpu-uuid GPU-<FULL-CUUUID> \
  --authorize-gpu-uuid GPU-<FULL-CUUUID>
```

本 runner 只要求完整规范化 UUID，不要求永久 GPU index；共享主体负责资源可用性、co-owner 与重启语义。若 parent/data/model contract、RGB cohort、dense unwrap 或 resource manifest 任一项无法安全确认，必须 fail-closed，不能改成仅推理消融或用旧分数冒充新三臂结果。

## 本轮 CPU 检查命令

交付后仅运行：

```bash
python -m py_compile scripts/tune_agrimoe_public_routes_dev.py tests/test_tune_agrimoe_public_routes_dev.py
pytest -q tests/test_tune_agrimoe_public_routes_dev.py
```

这些检查不构建模型、不 forward、不读取正式 Test/PlantDoc400 references，也不启动 GPU 进程。

## 主agent接管更新

完整GFM环境中单测已执行；修复Dense空MoE role、真实parent/provenance检查、
RGB/sanitize CPU验证、逐步原子更新记录与参数numel统计。原calibration loss键已确认存在，
现直接复用已跑通的warmup.calibration_metrics，避免第二套指标实现。
run默认拒绝没有注册共享资源launcher的直接启动。实际CUDA/三臂模型验证仍待执行，
单元通过与CPUvalidate不能冒充模型实验完成。

## 主agent实际验证与运行注册

- 旧v1 CPU校验在NaN wavelength等值检查处失败，尚无模型构建、forward或输出目录。
  原源码快照保留于logs/source_snapshots/tune_agrimoe_public_routes_dev_v1.py。
- NaN采用特征对象identity/存储位一致性比较，未重编码数据或移除unknown值。
- 相关完整环境测试11 passed，真实CPU validate --verify-data成功（data_verified=true）。
- v2科学注册：configs/development/agrimoe_public_routes_dev_20261010_v2.json；
  SHA d0dc57579572c4501fee7121dbb9a62a6787ed51e503131ff26297ff9008a367。
- 共享执行注册：configs/development/agrimoe_public_routes_gpu2_execution_20261010_v2.json；
  SHA e2c261a35ce329ed01a500b80f3d231e8393a73b0c3cbe9f9e8add9814d1046c。
- 新launcher scripts/run_agrimoe_public_routes_shared_gpu2.py及对应单测；
  run没有注册launcher时默认拒绝，避免绕过GPU2共享资源边界。
- tmux：agrimoe_public_routes_gpu2_20261010_v2。
  日志：logs/agrimoe_public_routes_gpu2_20261010_v2.log。
- 目前GPU2仅约18GiB空闲，未满足24GiB加载门槛，因此尚未构建/训练三臂模型。
  资源达到门槛后自动启动；40%显存上限、运行时至少6GiB、每臂重查，失败不自动重跑。
- 新指标字段为macro_dataset_task_token_f1，不是PlantDoc400 semantic accuracy。
- 逐步记录是复用warmup.write_json的更新文件，不能宣称它本身具有原子写保证；
  inference确认checkpoint的原子保证不变。完整结果审计应在writer退出后执行。

## 同预算micro2修订与实际完成结果

v2 micro4方案没有任何forward/训练输出，因显存不足在首个forward之前作明确修订。
旧v1/v2科学注册、执行注册与源码快照均保留，不覆盖产物。
v3三臂均为micro2accum64，effective128，各32updates/4096exposures/256calibration；
parent、名单、精度、LR、解码、noise、公开输入和筛查门槛不变。
辅助router batch统计可能随micro分组变化，不与旧warmup跨实验直接比较。
资源cap0.28，加载17500MiB/运行4000MiB；实际Dense进程约13032MiB。

科学注册SHA：230891d5328b0c7008fe414f762ce6f51397480d024d6ecc1a711d0826ae0a6b。
执行注册SHA：2e183032aa4b35411064607fb0ed9841af31c9638b95ddefe0e95b0211beb40d。
入口：scripts/tune_agrimoe_public_routes_micro2.py；
共享launcher：scripts/run_agrimoe_public_routes_micro2_gpu2.py；
profile回归：tests/test_agrimoe_public_routes_micro2.py。

真实三臂已经完成，退出0，所有step动态role都有有限、非零更新：
- Dense：macro F1=0.270379；只bridge+lora；shared FFN真正摘除了MoE模块。
- Token-only：0.307021；bridge+lora+moe；semantic progress始终0。
- Public semantic：0.318284；bridge+lora+moe；第8step后semantic progress为1。
- Dense参数5478681，MoE参数9243657；只声称增量updates/data预算匹配，不声称等参数/FLOPs。
- public对Dense+0.047905，对token+0.011263，taskwise最低-0.059114/-0.046322。
- 预注册development_screen=false，promote=false，不追加全量semantic训练。
- 完整Train各任务桶约2000，子集319–371，已排除严重数量失衡的猜测。
- 下一项诊断应依据Train-only公开输入/输出契约与路由交互，不扫描已曝光400确认。

证据：outputs/agrimoe_public_routes_dev_20261010_v3。
审计快照：outputs/agrimoe_paper_evidence_20261010_v3。
只有一个seed、一个共同MoE对齐parent短续训，不声称从零全量Dense对照、显著性或SOTA。
整体Goal仍未完成，没有新接受的正式模型或新候选独立确认。
