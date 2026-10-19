# AgriMoE 植物专用参数库：实测结果（2026-10-15）

## 结论

**两臂训练、全部预测及独立 CPU 审计完成，训练进程退出 0；新候选均不替换此前任务隔离版本，margin 继续门槛未通过。**
本轮为已消费 Development 的开发诊断，不是独立确认，不支持 SOTA 或正式 Test 改进声明。

## 植物 Development 主结果（同一 43 条，CDDM22 + PlantExpert21）

| 参数库 | 正确图 Token F1 | EM | 无图 Token F1 | 错图 Token F1 |
|---|---:|---:|---:|---:|
| parent（原植物库） | 0.637209 | 0.581395 | 0.637209 | 0.636102 |
| 植物普通 CE | 0.425194 | 0.000000 | 0.425194 | 0.424086 |
| 植物答案 margin | 0.435714 | 0.000000 | 0.435714 | 0.450078 |

margin 相对 parent 植物 F1 **−0.201495**，source 分层 paired bootstrap 95% CI **[−0.287597, −0.120930]**。
margin 相对 CE 仅 **+0.010520**，95% CI **[−0.002215, +0.034884]**，不显著且未达预设 +0.02。2000 次 bootstrap，seed20261013；未校正历史方案搜索。

### 分来源（正确图）

| 参数库 | CDDM F1 | CDDM EM | PlantExpert F1 | PlantExpert EM | PlantExpert 标准化整答案 top1 占比 |
|---|---:|---:|---:|---:|---:|
| parent | 0.962121 | 0.909091 | 0.296825 | 0.238095 | 0.809524 |
| plant_ce | 0.804545 | 0.000000 | 0.027778 | 0.000000 | 0.428571 |
| answer_margin | 0.804545 | 0.000000 | 0.049320 | 0.000000 | 0.285714 |

分散程度改善（0.809524→0.285714）不代表识别改善：margin 的植物 EM 为 0。

## 完整系统组合口径（256 条）

每份均为 **43 条本轮新植物预测 + 213 条此前封存 adapted 非植物预测**；逐行 provenance 与 checkpoint SHA 已记录。不是 256 条全部重新生成，也不是单 checkpoint 改进。

| 植物库 + 固定非植物库 | Macro dataset-task F1 | Micro F1 | EM |
|---|---:|---:|---:|
| parent | 0.472384 | 0.477157 | 0.203125 |
| plant_ce | 0.436832 | 0.441545 | 0.105469 |
| answer_margin | 0.438627 | 0.443312 | 0.105469 |

parent 组合为上一轮任务隔离系统，完整复现其主指标；本轮 parent43 条正确图预测也逐字复现旧封存结果。

## Train 内学习诊断（不用于挑 checkpoint）

64 条均衡 Train、16 条仅排除于本次更新的 probe；probe 不是独立／parent 未见确认集。

| 参数库 | Train EM | Train F1 | probe EM | probe F1 | 同80条平均正确答案 NLL |
|---|---:|---:|---:|---:|---:|
| parent | 0.062500 | 0.412500 | 0.062500 | 0.412500 | 2.086212 |
| plant_ce | 0.093750 | 0.495833 | 0.125000 | 0.516667 | 0.514550 |
| answer_margin | 0.062500 | 0.455818 | 0.062500 | 0.455833 | 0.498390 |

### 已观察到的问题与边界

- 正确答案 NLL 从 2.086212 降至 CE0.514550／margin0.498390，但均衡 Train EM 仍只有 9.375%／6.25%。损失下降不足以证明识别学会。
- parent 的64条 Train 输出为32条 `This is a tomato leaf.` 和32条 `Tomato`；训练后两个新库的32条 CDDM Train 全部变成 `This is a cherry leaf.`。这更像主导答案转移，不是有效去集中。
- 正确图和零视觉的植物 F1 在三库下分别完全相同。不能误称所有 raw 也完全相同：parent43/43、CE42/43、margin32/43 原始答案不变；margin 其他变化并未带来 F1 增益。错图也未形成有益差距。
- 封存后查看的现有 CDDM 植物 Dev 参考有21/22条包含 tomato（另1条 apple），parent 的高保留分不能视为广泛物种识别证据。本轮不事后换 cohort 或评分规则。
- 一些 margin 输出出现长对话续写。以上是失败机制的描述性证据，不是对架构原因的最终因果证明。
- zero 只清零视觉 tokens，不声称删除全部视觉元数据；wrong 依据公开 identity/content 配对，不保证物种不同。

## 固定训练与实际预算

- 两臂相同 parent 初始化；仅更新植物库；原213条非植物预测不动。每来源8实体、每实体4Train+1probe，64Train来自原23999Train，正标签原样。
- 每臂 final64 updates，micro2×accum4=effective8；64Train重复8轮，共512正曝光和512同图负答案 forward。无 best checkpoint 选择。
- fresh AdamW；bridge/LoRA/MoE各 LR1e−4，WD0.01，betas(0.9,0.999)，eps1e−8，clip1，seed20261013，无warmup，aux0，router noise0；训练capacity1.25、推理2。
- margin loss = positive LM + positive MoE + 0.1·mean(relu(0.1 + positive per-sample LM − negative per-sample LM))；负 MoE 权重0。CE也做负forward但no-grad。相同forward预算，不声称相同backward FLOPs。
- 实际128 updates、2048训练 teacher-forced sample-forwards、544 Train诊断 teacher-forced sample-forwards、240 Train诊断生成、396 Dev上下文生成，共636条真实自由生成；Dev9条件各44原完整batch上下文，保留43植物。
- GPU0用户授权共享，启动free29667MiB，allocator cap20GiB；实测峰值 reserved 8.246 GiB。未干预其他进程。

## 审计与封存

- 最终源码回归197 tests PASS；NaN安全审计回归65 tests PASS。
- 原冻结 auditor 的 `torch.equal` 对缺省波长NaN误报“negative changed target fields”，原失败日志与exit1保留。只在输出目录新增 v2，改为dtype/shape/device及tensor逐字节比较；真实数值变化、NaN删除、dtype/shape变化仍被拒绝。
- v2第一次直接路径CLI因导入路径缺少项目根失败，保留日志；正确使用模块CLI后通过。无训练／推理重跑，无冻结代码修改。
- CPU独立审计 `AUDIT_PASS`：验证共同seal、旧reference绑定、pack负样本来源、64+64有序更新、checkpoint、实际预算及评分复算；没有重放GPU训练，不夸大运行时声明。
- 正式三seed Test及Native400预测保持原hash；未读取Native references。
- 所有9组植物raw、3组组合raw、完整上下文、checkpoint、trace、prepare和Train诊断先共同seal，之后才提取Dev reference评分。

## 后续决策

不晋级、不追加这两臂训练、保留原任务隔离系统。下一项优先做 Train 内视觉桥接／物种答案token辨别诊断，并另行注册按来源、实体、答案形式分层的代表性验证口径；不能直接用这批已反复消费且类别偏斜的43条结果声称SOTA。

## 本轮新增文件

- `scripts/agrimoe_plant_answer_pack_v1.py` 及对应测试；
- `scripts/tune_agrimoe_plant_answer_margin_v1.py` 及对应测试；
- `scripts/audit_agrimoe_plant_answer_margin_v1.py` 及对应测试；
- `configs/development/agrimoe_plant_answer_margin_20261015_v1.json`；
- `docs/AGRIMOE_PLANT_ANSWER_MARGIN_PROTOCOL_20261015.md`、本指标报告；
- 新增 selection audit、注册绑定日志、本轮独立 outputs目录及其中NaN审计修正版；没有覆盖旧权重、预测或协议。

## 证据索引

- 输出：`outputs/agrimoe_plant_answer_margin_20261015_v1/`
- 指标：`result.json`；审计：`completion_audit.json`；描述性分析：`diagnostic_interpretation.json`；后续状态：`next_step_status.json`；
- 注册和代码绑定：`registration.json`、`prepare.json`；共同预测seal：`prediction_seal.json`；最终证据：`paper_evidence_manifest.json`。
- result SHA256：`3e4f8436c27802c601317be35c92a91c323760e77cae0159d12461807b3056b4`。

