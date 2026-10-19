# AgriMoE 四阶段有门槛调优

日期：2026-10-13。用户授权依次执行四阶段；SOTA 是追求目标，不是预先承诺结果。

## 全局边界

- 所有方案选择只在 Train/Development 完成，不用正式 Test 选择超参数。
- 不重跑旧三 seed Test，不覆盖旧权重/预测/协议/证据，不读取 Native references。
- 不干预其他用户 GPU 进程；每次实际启动核验 UUID、无 compute apps、空闲至少 30,000 MiB。
- 首次 forward/训练前冻结样本、代码、checkpoint、预算、scorer 与门槛；失败保留。
- 新预测全部联合 seal 后评分。交付 F1/EM、配对 CI、逐任务退化、预算与审计。
- 已消费开发集的配对 CI 是探索性、条件性证据，不能当独立确认或保证泛化。

## 第一阶段：冻结视觉路径定位

注册：`configs/development/agrimoe_visual_path_20261013_v1.json`。
入口：`scripts/diagnose_agrimoe_visual_path_v1.py`。

固定上轮 regularizer-fixed checkpoint（恢复正式 epoch1 parent 后精确覆盖 fixed 参数），
沿用 256 条已消费 Development；正确、零视觉、错视觉三条件，每条件 256 条。
同 dataset/modality 内 donor 一对一置换，拒绝相同 pair 或相同视觉内容，不根据答案重选。

预算：micro2；greedy 96/2；eval capacity2.0；768 条生成、768 条 answer-free LM 探针；
optimizer updates/backward 均为 0。不新增 reference-conditioned LM forward。

测量：input/projector 有效 token 均值与 RMS、Q-Former/query projection/decoder prefix
有效槽距离、prefix/text embedding RMS、原始 next-token JS 与 argmax 变化，以及三条件 F1/EM。
原始 logits 不含生成首 token processor；不冒充实际 processed 生成概率。
正确视觉生成必须精确复现已封存 baseline，否则停止、审计，不据此选择训练。

解释规则：非有限/精确不变的中间表示首先排查工程契约；非零响应不等于视觉有用。
若视觉表示与输出都有变化但正确图像无可靠收益，不直接宣称视觉桥接或数据集已经坏掉。
只根据复现的路径证据提出一个可检验假设，不启动模块/参数扫参。

## 第二阶段：单因素、同预算最小训练对照

第一阶段完成并复核后，另行冻结唯一候选、相同 parent、相同 Train 流、曝光和更新预算；
使用相同问题合同和 greedy evaluator。不能把诊断样本当作独立确认，也不能混合候选评分与生成。
具体训练因子必须由第一阶段结果与既有失败实验决定，不能事先假装已定位根因；
实际注册与执行记录见下方更新。

预定继续门槛（所有条件同时满足）：

- macro dataset-task Token F1 增益至少 0.02；
- paired CI 下界大于 0；
- 每个 task category 的退化不超过 0.02；
- micro Token F1 不下降。

这是开发筛选门槛，不是 SOTA 标准。只使用固定最终 checkpoint，不按开发成绩追训或挑 epoch。

## 第三阶段：有条件扩大并验证三 seed

仅第二阶段通过全部门槛才注册扩大训练。扩大前重新冻结训练流、总曝光、优化器/调度、三 seed、
输出目录、完整开发评估及停止规则。报告 mean ± std，不挑最好 seed，保证控制线可比。
第二阶段失败则本配方不进入第三阶段；记录停止决定，不为小幅正值自动追加预算。

## 第四阶段：唯一候选冻结、独立确认与论文比较

必须先建立未被训练/开发选模消费的新确认数据，按图像/scene/地块/来源组隔离，审计 exact 与近重复，
验证标注/任务合同，再冻结唯一候选和比较政策。预测 seal 后一次性评分；失败后不得在该确认集扫参。

当前数据审计未发现可直接用于 3B 新候选的已注册未消费确认集：

- 双源 23,999 Train / 2,283 Calibration；完整 Calibration 已用于正式校准/开发。
- 多源 4,867 Development 已用于验收；103/104/256 是重复使用的小开发 cohort。
- 旧补充图像池的 pHash 通过不等于标注合同通过，不能直接当确认 cohort。
- 旧 Native400 属于另一条已消费实验线，不得为新 AgriMoE 候选背书。

因此第四阶段的数据前提尚未满足；不能通过重命名旧 split 解决。
新模型不能覆盖旧正式结果。论文统一 evaluator、样本、指标，并明确 3B/7B、训练预算差异。
超过已复现基线仍不自动等于领域 SOTA；需在最终论文定位下覆盖相关方法并给出限制。

## 状态与证据

第一阶段输出：`outputs/agrimoe_visual_path_20261013_v1/`。
其余阶段实际注册、结果、继续/停止决定在产生后追加到本文件，不将计划写成已完成实验。

### 执行更新

第一阶段已完成：正确/零/错视觉宏F1为0.412925/0.411578/0.409545；
正确视觉优势两项CI均包含0。视觉前缀响应非零，未发现精确断链；独立AUDIT_PASS。
详细报告：`docs/AGRIMOE_VISUAL_PATH_METRICS_20261013.md`。

第二阶段在第一阶段复核后已注册并启动：

- `configs/development/agrimoe_connector_alignment_20261013_v2.json`。
- `scripts/tune_agrimoe_connector_alignment_v1.py`。
- `outputs/agrimoe_connector_alignment_20261013_v2/`。
- 单因素为joint（bridge/LoRA/MoE）与connector-only（仅bridge）参数更新策略；
  不增加模块、参数或prefix槽。假设是先对齐连接器比共同适配更稳健，不宣称根因已定位。
- 每臂512个唯一Train视觉组（两源各256）、64更新、micro2×accum4、512曝光、一遍固定流。
  Train选择不依据答案/分数；真实样本身份在prepare阶段冻结，两臂完全一致。
- fresh AdamW，所有活跃组LR1e-4、WD.01、betas(.9,.999)、eps1e-8、clip1；
  BF16、无warmup、router noise0；sample-balanced LM + 修复后的MoE正则，Stage2辅助权重0。
- 控制臂9,243,657个可训练参数；不同参数数/冻结反传成本不称为参数/FLOPs匹配。
- 门槛同时适用于**joint对照与冻结parent**，防止仅因joint退化晋级。
  两项均须宏F1增益至少.02、CI下界>0、每task category退化不超过.02、micro F1不降。
- v1在GPU4预检遇其他任务而拒绝，0模型forward/更新；v2仅改绑空闲GPU1，
  原科学配置、样本、代码、预算不变。失败记录不覆盖，未干预其他用户进程。

第二阶段现已完成，退出0、AUDIT_PASS、72项回归通过：parent/joint/connector-only宏F1为
0.412925/0.448020/0.404521。connector-only门槛FAIL，不扩大该配方。
joint的事后parent比较为+0.035095，CI[0.011014,0.058418]，但植物识别category下降−0.064673，
不满足0.02保护线；不事后将control直接晋级。详细报告：
`docs/AGRIMOE_CONNECTOR_ALIGNMENT_METRICS_20261013.md`。

第三阶段扩大与三seed**未执行：门槛拒绝**。第四阶段确认**未执行：无合格冻结候选，
新独立确认数据前提未满足**。四阶段目标/SOTA尚未达到，不能将计划或拒绝决定写成正式新结果。
后续方向为joint下植物识别保持/更新稳定性的单因素开发对照，另注册后才能启动。
