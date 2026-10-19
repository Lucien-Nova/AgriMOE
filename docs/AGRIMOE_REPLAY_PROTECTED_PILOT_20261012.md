# AgriMoE 回放保护数据扩展：预注册与执行状态

## 目标与边界

目标是检验保留原任务曝光量的数据扩展是否优于等曝光量、等更新数的
原任务回放，不承诺提高指标或达到外部 SOTA。
正式三 seed Test、Native Dense 400 条预测、正式权重与他人 GPU 进程均不修改。
这里只做 Train 更新和 Development 筛选，不自动启动 Test 或全量训练。

## 上轮结论

上轮六源 pilot 的 Development macro dataset-task Token F1 差值为
-0.076562，paired 95% CI [-0.114764, -0.042282]，全部继续门槛失败。
旧配比不追加训练。该实验将原任务曝光由 4096 降至 1536，不能据此断言
“更多数据无效”，也不能从两臂最后一批 loss 推断模型效果。

## 新轮预注册

配置：`configs/development/agrimoe_replay_protected_pilot_20261012_v1.json`。
共同 parent 为正式 seed20260911 epoch1，fresh AdamW，不使用失败候选作为 parent。

| 项目 | Control | Replay-protected expansion |
|---|---:|---:|
| CDDM 曝光 | 4096 | 2048 |
| PlantExpertVQA 曝光 | 4096 | 2048 |
| Agriculture-Vision 曝光 | 0 | 1536 |
| BigEarthNet-S2 曝光 | 0 | 1536 |
| SICKLE 曝光 | 0 | 624 |
| WHU-Hi 曝光 | 0 | 400 |
| 总曝光 | 8192 | 8192 |
| 唯一视觉组 | 4096 | 8192 |
| 更新数 | 64 | 64 |

两臂原任务流严格复用上一轮封存的 control 4096 条，顺序相同且完整保留。
每个 microbatch 一条原任务、一条第二槽样本；control 第二槽回放原数据，
expanded 第二槽使用新增数据。两张 GPU 都接触两类槽，避免 rank/source 混杂。

GPU1/GPU5 DDP；每 rank microbatch2、accum32、world2，global batch128。
BF16，bridge/LoRA LR1e-5、MoE LR1e-4，AdamW betas(.9,.999)、eps1e-8、WD.01，
梯度裁剪1.0，无 router noise，不解冻 top decoder。
每卡 allocator fraction .62，加载前至少 30000 MiB 可用；不终止外部任务。
最大 accepted 128 updates / 16384 exposures，不自动工程重试。

## 数据契约放行条件

初步只读审计提出正式六任务表与 source task ID 命名空间、question embedding、
modality 与视觉生成来源可能不一致。进一步核验实际生成实现、manifest task
名称与 provenance，而不是把“缺少断言”直接解释成已证实不兼容。
**实际契约未放行前不启动 GPU 训练。** CPU 数据打包不等于训练已启动。
审计已定位 Agriculture-Vision 的 768 条合法数值 2/3 对应 anomaly tasks，
并非正式 health/disease tasks；仅屏蔽越界 ID 不够。
修订配置：`configs/development/agrimoe_replay_protected_objective_amendment_20261012_v1.json`。
两臂共同使用 language-only objective（auxiliary_weight=0），新增源的全部 4096 个
task ID 均置为缺失，原任务 canonical ID 保留，不改变 parent tensor topology。
这是训练前显式注册的目标变更；与上轮 aux=.2 不能当完全相同条件作跨轮因果比较。
缓存文本仍有 raw/formatted 输入差异，但不再通过辅助对比损失影响优化。
语言问题本身保留各源既有问答契约，未称其文本分布相同。

契约放行审计：`outputs/agrimoe_replay_protected_contract_20261012_v1/audit.json`，
10 项断言通过，SHA256：
`6207d227542961ccc37c926ffc746736a9b5baff00916d5692123145e268fbb2`。
Stage1B/DOFA/vocabulary SHA 与生成实现兼容，modality 编号同为 RGB0/MSI1/HSI2。
历史 Qwen 权重未记录分片 SHA，不虚称两次构建权重已逐字节证明相同。

## Development 与停止门槛

固定 104 条 Development，seed20260920，每 dataset/task/mode stratum cap4；
ordered ID SHA `c33eece9699da4f48432c26169d2b760970afd79534c55c7b7a472ad0f715921`。
primary 为所有 answer mode 的 macro dataset-task Token F1。
paired stratified bootstrap2000、seed20261013。
全部条件必须满足：gain>=.02、95% CI lower>0、CDDM/Plant drop<=.02、mode drop<=.03。
失败停止该回放方案；通过仅允许另行预注册更大 Development 确认，不自动全量训练。

该 104 条已多次用于筛选，并且不覆盖 Agriculture-Vision，不能称为独立确认。
等曝光/等更新不代表等 token/FLOPs。单 seed pilot 不能替代正式 mean±std。
最终论文应同时保留负结果与成功结果，不挑 seed、不混同 3B AgriMoE 与 7B native LoRA。

## 当前状态

最终更新：两臂104/104 Development 预测与 paired bootstrap 已完成，v2恢复 exit0。
Control primary0.219460，expanded0.213042，delta−0.006418，
95% CI[−0.047491,0.032007]，p0.738631，全部继续条件失败。
**停止此回放配方，不追加训练、不晋级、不运行正式 Test。**
最终结果说明：`docs/AGRIMOE_REPLAY_PROTECTED_RESULT_20261012.md`。
独立完成审计状态 COMPLETE，最终联合回归194 passed。
原 pipeline 与 v1恢复的失败状态保留；成功状态是
`outputs/agrimoe_replay_protected_contract_20261012_v1/evaluation_resume_status_v2.json`。
v1恢复完成control104预测后因 sealed evaluator 缺失 balanced 名称而汇总失败；
v2独立包装只显式提供原同一评分模块，复用已有control104，仅补expanded104。
control.progress.pt 与恢复前副本SHA一致，最终预测逐条一致，额外训练0。
以下保留注册、训练、启动与恢复过程的历史记录。

更新：两臂训练已完整结束，训练阶段 exit code 0。原一次性流程在
checkpoint-binding 命令缺少必需的 `--checkpoint ARM=PATH` 时失败。
保留原 `FAILED_NO_RETRY` 状态与日志，未修改 sealed evaluator，未重跑训练。
仅评估恢复注册：`configs/development/agrimoe_replay_protected_evaluation_resume_20261012_v1.json`，
额外训练 updates/exposures 均为 0，checkpoint SHA、cohort 与 gate 不变。
已显式绑定两臂 checkpoint 并通过 CPU validate；评估进程 PID `2245478`。
恢复状态：`outputs/agrimoe_replay_protected_contract_20261012_v1/evaluation_resume_status.json`。

| Arm | Updates | Exposures | Mean LM loss | Last batch LM loss | Max preclip norm | Clipped steps | Runtime seconds | Input visual tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| control_original_mix | 64 | 8192 | 1.551932 | 1.246076 | 21.028578 | 64 | 1030.247 | 1605632 |
| expanded_balanced_mix | 64 | 8192 | 1.620527 | 1.082767 | 64.178528 | 64 | 761.795 | 2042144 |

两臂 fresh optimizer、auxiliary_weight=0，共同 parent 参数 hash 一致。
新增源 task mask4096、control mask0。loss 不可用来跨 mixture 判断有效性。
输入视觉 token 与时间不同，再次表明这是同曝光/更新预算，不是同 FLOPs。

以下为启动时核验历史（不是当前未训练状态）：

- 新配方与训练目标修订已预注册，CPU 打包完成且封存。
- 原任务回放每臂 4096 次，新臂 8192 个唯一视觉组；确认无曝光削减。
- 契约审计、配置绑定检查、21 个分层 CPU collator 检查均通过。
- 固定 Development cohort 检查通过：104 条、顺序 SHA 一致，raw/normalized ID 交集均为 0。
- 2026-10-12 19:18（Asia/Shanghai）已启动后台一次性流程，PID `2000130`。
  此状态仅表示已启动流程；实际训练步数以 rank updates 为准，尚无新轮提升结果。
- NCCL 两 rank 通信通过；已独立核验 control 首次更新：loss1.939233、
  裁剪前梯度与更新后参数哈希两 rank 一致，峰值 allocated 约 10091/8438 MiB。
  此为工程启动证据，不是效果提升证据。
  审计：`outputs/agrimoe_replay_protected_contract_20261012_v1/startup_verified.json`。

执行 seal：`configs/development/agrimoe_replay_protected_execution_seal_20261012_v1.json`，
SHA256 `8446c52a7044bf8b80224daadc9f332bb3e20d00c2aff0a5cbb0c3a59cc89146`。
后台流程会在训练完成后自动绑定两臂 checkpoints，再做 CPU cohort 校验、
GPU5 Development 预测、评分、paired bootstrap；之后停止，不自动扩训或运行 Test。
任何阶段失败均写 `FAILED_NO_RETRY`，不能不审计失败曝光量就重新启动。

进度入口：

```bash
cat outputs/agrimoe_replay_protected_pipeline_20261012_v1/status.json
tail -n 10 outputs/agrimoe_replay_protected_pipeline_20261012_v1/training.log
```

逐步预算、loss、裁剪与梯度/参数两 rank 同步证据保存于
`outputs/agrimoe_replay_protected_pilot_20261012_v1/<arm>/rank_0_updates.json`。
最终评分保存于 `outputs/agrimoe_replay_protected_development_20261012_v1/result.json`。

联合回归：新轮四个测试文件与旧轮三个测试文件合计 **183 passed**；
14 个依赖弃用 warning，不影响测试结果。
新 Train pack SHA256：
`0617b1e288cdde36c904659c2e2299cfec51e04c14da60d1e73e95dd99ecfe57`。
训练目标修订 SHA256：
`11e57f1abc10ba3f6b651596960b2e1fbd6723cd2e14fd745bbc6e74b86fea7b`。
