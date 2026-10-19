# AgriMoE MoE学习率任务保持单因素实验

日期：2026-10-14。训练/预测退出0，预注册两臂门槛FAIL；独立CPU审计v3 PASS，报告不把开发指标当作独立确认或SOTA。

## 配置与预算

- 注册：`configs/development/agrimoe_moe_lr_retention_20261014_v1.json`。
- 模型：AgriMoE Qwen2.5-3B、相同视觉连接器、LoRA及semantic residual Top-2 MoE；不是Native7B候选。
- 完整epoch1 parent恢复后精确覆盖regularizer-fixed checkpoint。两臂同初始化、同seed20261013、同样本顺序、全部三组活跃9,243,657参数，只有MoE LR不同。
- joint：bridge/LoRA/MoE均1e-4；candidate：bridge/LoRA 1e-4，MoE 2.5e-5。所有64步记录实际组LR，无scheduler/warmup/noise。
- Train 512唯一视觉组，CDDM/PlantExpertVQA各256；64updates/arm，micro2×accum4=effective8，一遍512曝光。合计128updates/1024曝光。
- fresh AdamW WD.01、betas(.9,.999)、eps1e-8、clip1、BF16；sample-balanced LM+修复后MoE正则，Stage2辅助权重0；最终64checkpoint，不挑epoch。
- Development为256条已消费双源样本；greedy96/min2、micro2、eval capacity2、统一formal prompt/task-only语义。生成使用sentinel答案，两臂预测共同seal后评分。
- 每臂同updates/exposures，不称FLOPs/预算与外部7B模型等价。GPU1 UUID预检无compute apps/free>=30000MiB，不干预其他用户。

## 指标

宏F1为macro dataset-task；不能直接与188743条外部Test macro-task相比。

| 模型 | 宏Token F1 | Micro Token F1 | Macro EM | Micro EM | 植物识别F1（43条样本加权） |
|---|---:|---:|---:|---:|---:|
| parent | 0.412925 | 0.417435 | 0.138889 | 0.140625 | 0.637209 |
| 本轮joint | 0.441973 | 0.446988 | 0.183622 | 0.187500 | 0.573828 |
| MoE LR ×0.25 | 0.442893 | 0.447758 | 0.153860 | 0.156250 | 0.577962 |

| 比较（after−before） | 宏F1增益 | 95%配对CI | 最差task category变化 | 预注册门槛 |
|---|---:|---|---:|---|
| 候选−本轮joint | +0.000920 | [-0.010829, +0.013838] | -0.023177 | FAIL |
| 候选−parent | +0.029968 | [+0.004924, +0.053917] | -0.059247 | FAIL |
| 本轮joint−parent（描述性） | +0.029048 | [+0.005266, +0.052127] | -0.063381 | 不晋级control |

Bootstrap按dataset-task分层配对重采样2000次，seed20261013；已反复使用Dev，CI为探索性条件证据，非独立确认。

## 逐任务增益（候选−本轮joint）

| 描述task0 | 植物task1 | 健康task2 | 疾病task3 | 症状task4 | 推理task5 |
|---:|---:|---:|---:|---:|---:|
| -0.009860 | +0.004134 | +0.015910 | -0.023177 | +0.001322 | +0.016672 |

## 结论

- 候选相对本轮joint只提升0.000919661（0.092个百分点），CI跨零，未到预注册0.02；Micro EM下降0.03125（3.125个百分点）。
- 植物识别相对joint只增加0.004134（0.413个百分点），相对parent仍下降0.059247；PlantExpertVQA植物识别相对parent下降0.145125。更新幅度减为1/4未解决目标退化。
- 疾病task3相对joint下降0.023177，同样超过0.02保护线。相对parent虽有总体宏F1增益，但不能忽略植物退化而晋级。
- `continue_gate_passed=false`、`promote=false`、不放大此配方、不追加三seed、不使用确认集扫LR。
- 本轮joint宏F1为0.441973，区别于历史joint的0.448020。只用本轮同初始化/同流对照评估候选，不混用历史最佳control，也未声称训练重现历史逐条结果。差异原因未定位，不宣称具体根因。
- **SOTA未达到；本轮没有合格新候选。**旧正式Test未重跑，Native refs未读取，旧资产不覆盖。

## 审计边界与工程记录

- 新旧联合CPU回归90 passed（14项第三方依赖弃用warning）。
- v1审计把runner完整模型initial/frozen fingerprint误当small checkpoint，因此失败`frozen list differs`，原audit.log保留。后续scope修订仅CPU，不改注册/模型/预测/指标，不重跑训练。
- prepare固定输入flat hash与pinned manifest的传递绑定应分别报告；不是伪造缺失flat entries或放宽资产一致性。
- 完整基座初始一致性和冻结不变性是运行时完整fingerprint记录，CPU审计不能独立重验未保存基座；小checkpoint可独立逐tensor检查key/dtype/finite/实际变更。
- 所有代码、配置、输出和审计修订随后汇入本轮paper evidence manifest。

### 最终审计结果

- `completion_audit.json` schema `agrimoe.moe_lr_retention.completion_audit.v3`，状态 **AUDIT_PASS**。三项paired comparison/CI和两项gate独立复算一致。
- 输入coverage：893项prepare直接hash，4份prepare hash绑定manifest的直接条目形成973项验证闭包；其中80项仅传递绑定，逐项报告，未修改prepare。
- 旧paper32+56条目、prior20及9保护资产实际hash匹配；四manifest在首次forward前已被prepare固定SHA，传递绑定不是事后补注册。
- 审计v2另发现flat inputs未列全部manifest条目；v3验证传递绑定，仍拒绝无锚点、额外路径、冲突hash或被改资产。原v1失败日志保留，v2失败输出未持久化，如实记录。
- v2/v3 CPU审计修订单测46 passed；完整基座仅runtime record限制仍保留，没有以工程修订替换任何指标或门槛。
- 本轮GPU进程已退出，GPU1释放；没有后台追加训练。配方停止，未开启扩大/三seed/独立确认。
