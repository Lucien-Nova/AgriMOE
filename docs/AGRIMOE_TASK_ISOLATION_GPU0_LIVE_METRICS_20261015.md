# AgriMoE 双参数库：GPU0 真实推理验证

日期：2026-10-15。状态：真实推理完成、进程及入口退出0、独立CPU完成审计AUDIT_PASS。本文是此前CPU重放报告的后续验证，不覆盖此前封存文件。

## 资源与实现

- 用户明确授权使用GPU0后，另注册共享入口与配置；未修改旧live v1的30000MiB/无compute apps条件，也未覆盖其PREPARED记录。
- GPU0为A40，UUID `GPU-cda6fe81-63da-c256-362d-226bd355b6e1`；启动前free29667MiB，保留原有GPU进程，不signal/终止其他进程。
- 共享合同：至少24000MiB free；本进程PyTorch allocator cap20GiB。实际运行时记录peak allocated6356225536 bytes、peak reserved6532628480 bytes（6.084GiB）。allocator数值不含其他用户进程或全部CUDA上下文开销，不是全设备峰值。
- 仅一个Qwen2.5-3B基座，保留parent和adapted两套small checkpoint；不是single-checkpoint模型，也不是Native7B。
- task_id=1使用parent；task_id=0、2、3、4、5使用adapted。只使用公开任务元数据，不按reference、类别、source或正确性挑选模型。
- 保留原始完整batch2，各batch先adapted、再parent生成，之后按task_id选行。混合任务batch不拆开，保留MoE容量上下文。
- 原256条已消费Development、greedy96/min2、eval capacity2。真实生成parent256条、adapted256条，共512条；isolated256条为公开规则选择的系统输出，不额外宣称第三次完整forward。
- 三份raw与provenance共同seal后才评分。训练更新0、无optimizer、无自动重跑或追加预算。

## 实测指标

Macro F1为macro dataset-task，不可与外部全Test macro-task直接比较。植物指标分别为43条植物识别与其中21条PlantExpert植物识别的样本均值。

| 模型 | 来源 | Macro Token F1 | Micro Token F1 | Micro EM | 植物识别F1 | PlantExpert植物F1 |
|---|---|---:|---:|---:|---:|---:|
| parent | 本轮真实生成 | 0.412925 | 0.417435 | 0.140625 | 0.637209 | 0.296825 |
| joint | 历史封存control | 0.441609 | 0.446541 | 0.191406 | 0.591916 | 0.180272 |
| adapted margin | 本轮真实生成 | 0.460597 | 0.465643 | 0.195313 | 0.568660 | 0.132653 |
| task isolation | 本轮真实双参数库输出 | 0.472384 | 0.477157 | 0.203125 | 0.637209 | 0.296825 |

**逐字复现检查：parent256/256、adapted256/256均与各自旧封存预测一致。** 本轮真实系统输出也因此与此前历史重放逐字一致；现在验证了实际参数切换能产生该输出，而不只是CPU拼接可达性。

| isolation−对照 | Macro F1 gain | 95% paired CI | 最差task类别变化 |
|---|---:|---|---:|
| 历史joint | +0.030774 | [+0.010014, +0.053019] | -0.000090 |
| 本轮parent | +0.059459 | [+0.044300, +0.074898] | 0 |
| 本轮adapted | +0.011787 | [-0.008100, +0.031628] | 0 |

Bootstrap沿用dataset-task分层、2000次、seed20261013。CI是已消费Development上的条件性比较，未校正多轮方案搜索，不能当作独立确认。

## 结论与限制

- 参数隔离使植物识别F1相对adapted恢复6.855个百分点，PlantExpert植物识别恢复16.417个百分点，其他task沿用adapted输出。
- 这是保护parent能力，不是植物识别能力超过parent。CDDM植物EM从adapted21/22退回parent20/22，不能称所有source无损。
- 整体相对adapted增加1.179个百分点，但CI跨零；不能声称显著优于adapted。相对历史joint改善3.077个百分点，仍仅为同一已消费Development的比较。
- **输出集中问题仍未解决**：PlantExpert植物识别沿用parent，仍有17/21输出Tomato。不能把恢复识别指标说成修好了视觉辨别根因。
- 规则是根据此前Development证据选择的posthoc双参数库策略，不是新的独立预注册确认。`promote=false`，没有替换正式AgriMoE，没有直接扩大三seed训练。
- SOTA尚未达到。未重跑正式Test；Native400、旧权重/预测/协议未覆盖，Native references未读取。
- 下一步应针对Train监督中的实体辨别与共享更新干扰注册新实验，目标是减少集中、超过parent而非仅恢复parent；本轮不自动启动新训练。

## 审计与产物

- 共享入口及其相关回归123 passed，14项第三方依赖warning。
- CPU审计逐条核验256条路由及原batch上下文；独立重算F1/EM、三项paired bootstrap与逐任务变化，核验1438份runtime hash、102项直接输入hash及9项保护资产。
- GPU执行顺序及allocator峰值属于冻结代码/运行时记录；CPU审计验证其一致性，不声称重新运行CUDA或外部独立测量峰值。
- 共享入口：`scripts/validate_agrimoe_task_isolation_shared_v1.py`；测试：`tests/test_validate_agrimoe_task_isolation_shared_v1.py`。
- 注册：`configs/development/agrimoe_task_isolation_shared_gpu0_20261015_v1.json`。
- 输出：`outputs/agrimoe_task_isolation_shared_gpu0_20261015_v1/`，含三臂raw/scored、provenance、共同seal、result、独立审计脚本/结果、退出码及日志。
- 本轮进程正常退出、释放自身GPU显存；原有GPU0进程仍在，没有后台追加任务。
- `result.json` SHA256：`12738979cfd42b6e2fda624a12637a2adf781f7586ab2d36dad8dfc523259830`。
