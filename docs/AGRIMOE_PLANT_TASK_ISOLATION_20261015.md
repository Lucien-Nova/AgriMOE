# 植物识别退化：诊断、任务隔离与验证边界

日期：2026-10-15。当前状态：CPU诊断完成、任务参数库实现完成、历史预测重放审计PASS；尚无本候选的真实GPU推理结果，未晋级。不能将下表称为新训练结果、独立确认或SOTA。

## 一、定位结果

来源：`outputs/agrimoe_plant_margin_trace_20261015_v1/report.json`。只读取已消费Train/Development证据；首先核验旧实验exit0、completion audit及共同seal。

| PlantExpertVQA植物识别，21条 | parent | joint | visual margin |
|---|---:|---:|---:|
| EM正确条数 | 5 | 3 | 2 |
| 最集中输出 | Tomato | Grape | Grape |
| 集中条数 | 17/21 | 17/21 | 16/21 |

- parent到margin，原本5条正确预测全部退化，仅另外恢复2条。CDDM植物识别则从20/22变为21/22：两个source的变化相反。
- 80条eligible Train中，两臂78/80 hinge激活；平均wrong−correct语言loss为joint -0.00827、margin -0.00725，没有形成要求的+0.1间隔。margin最后16步eligible 22/22仍激活。
- 首末段loss来自不同单次曝光样本，不能当作同样本前后复测；loss下降也不能替代自由生成准确率。
- 证据与共享更新干扰相容，但没有证明因果。输出集中在parent中已经存在，新训练主要改变主导答案，不是从无到有制造集中。

## 二、本轮修复范围

采用可审计的**公开任务参数隔离**：task_id=1使用fixed parent small checkpoint；其余task_id=0、2、3、4、5使用visual-margin checkpoint。不看答案、预测置信度、图像类别或source挑选模型。

- 一个冻结3B基座、两套small checkpoint，每套643张量、9,243,657元素；384张量不同。不是single-checkpoint改进，也不是Native7B。
- `TaskAdapterBank`仅inference模式可切换；两库完整校验keys/shape/dtype/finite后再copy，快照与调用者tensor解耦，不改库外参数。
- 不训练、不改标签/scorer、不重跑正式Test、不读取Native references。
- 这是针对退化的保护性隔离，不是对输出集中根因的修复。它恢复parent预测，也保留parent的Tomato偏置。

## 三、已完成的CPU重放比较

规则在本轮重放评分前固定、raw预测/provenance先seal后评分；但规则来自已见开发结果，因此**是posthoc开发选择，不是事前独立预注册**。

| 256条已消费Development | Macro dataset-task F1 | Micro F1 | Micro EM | 植物识别43条F1 | PlantExpert植物21条F1 |
|---|---:|---:|---:|---:|---:|
| parent | 0.412925 | 0.417435 | 0.140625 | 0.637209 | 0.296825 |
| 本轮joint | 0.441609 | 0.446541 | 0.191406 | 0.591916 | 0.180272 |
| margin | 0.460597 | 0.465643 | 0.195313 | 0.568660 | 0.132653 |
| task-isolation历史重放 | 0.472384 | 0.477157 | 0.203125 | 0.637209 | 0.296825 |

| 重放−对照 | Macro F1 gain | 95% paired CI | 最差task类别变化 |
|---|---:|---|---:|
| joint | +0.030774 | [+0.010014, +0.053019] | -0.000090 |
| parent | +0.059459 | [+0.044300, +0.074898] | 0 |
| margin | +0.011787 | [-0.008100, +0.031628] | 0 |

- 路由43条来自parent、213条来自adapted；256条逐一核验provenance、ID、task与封存源预测完全一致，结果为REPLAY_AUDIT_PASS。
- 相对margin，植物F1恢复6.855个百分点，但整体增益CI跨零，不能声称显著优于margin。CDDM植物识别退回parent的20/22，不能声称所有source均无损。
- 相对joint/parent的旧阈值算术检查为true，仅记录为descriptive_gate_results，不等于合格候选通过预注册或获准晋级；`promote=false`。
- Bootstrap沿用dataset-task分层、2000次、seed20261013；CI未校正历次配方选择，不是独立泛化证据。
- 本轮新训练更新0、真实新生成0。双参数库在实际GPU模型中的行为尚未验证。

## 四、真正GPU验证必须满足的合同

旧生成每批2条。真实验证不能将mixed-task batch按任务拆开，否则可能改变MoE容量/路由上下文。须保留原始完整batch，两个参数库分别生成，再根据公开task_id取行；记录两库512条真实sample-generations以及组合256条，不调用训练或optimizer。

三臂raw（parent、adapted、isolated）共同seal后才读取已消费Development references；逐字核验parent/adapted与旧封存结果能否重现。即使重现，也仍不是未消费cohort上的独立确认。

启动前要求完整GPU UUID、无compute apps、可用显存至少30000MiB。当前资源核查各GPU均有其他任务，不抢占、不终止他人进程、不自动排队训练。真实推理入口准备与资源检查状态单独保存在live输出，不覆盖本轮replay。

若真实推理通过，只能确立这一双参数库保护方案可运行；集中问题仍需要新的Train监督/视觉辨别验证，不能因重放数字更高就宣传解决或SOTA。

## 文件与审计

- 诊断：`scripts/diagnose_agrimoe_plant_margin_trace_v1.py`及对应tests。
- 参数库：`scripts/agrimoe_task_adapter_bank_v1.py`及对应tests。
- 重放：`scripts/replay_agrimoe_task_isolation_v1.py`及对应tests。
- 注册：`configs/development/agrimoe_task_isolation_replay_20261015_v1.json`。
- 输出：`outputs/agrimoe_task_isolation_replay_20261015_v1/`，含registration、raw、provenance、seal、scored、result、replay_audit。
- 关键结果SHA256：`5c1ae921ebe0b263caf0790931c7776429e8c90e9ac8c41984ed2083ba16af57`。

## 实际准备及资源检查

- 新真实推理入口：`scripts/validate_agrimoe_task_isolation_live_v1.py`，对应mock tests14项。
- live注册：`configs/development/agrimoe_task_isolation_live_20261015_v1.json`；输出：`outputs/agrimoe_task_isolation_live_20261015_v1/`。
- 实际CPU prepare已通过，冻结1436份runtime文件和100项直接输入hash，未load cache/checkpoint/model。
- 实际执行`--mode run`资源检查退出2，消息为`RESOURCE_UNAVAILABLE: GPU free memory below floor`；未创建`run_started.lock`、`failure.json`、预测或结果文件。pipeline仍为PREPARED，既未forward，也未训练。
- GPU1完整UUID为`GPU-abd59f3c-32e3-aeca-8b87-94720edc5d25`。全卡核查没有同时满足“无compute apps且free至少30000MiB”的卡。没有终止任何进程，没有后台队列；资源恢复后才可再次尝试同一尚未开始的run。
- 全新及旧margin联合回归175 passed（14项第三方依赖warning）；最终去除非功能性注释后live专测再次14 passed。
- 本轮只完成了退化保护方案的代码及重放验证。**输出集中根因仍未修复，真实模型效果仍待GPU验证**；不将当前任务宣称为全部调优完成。
