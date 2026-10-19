# AgriMoE 回放保护数据优化：最终 Development 筛选结果

## 决策

**STOP_THIS_REPLAY_RECIPE_WITHOUT_TEST**。
本轮完成预算有界的同曝光/同更新对照，没有发现新增四源数据带来可靠整体提升，
且未通过原任务退化限制。不追加该配方全量训练、不晋级正式模型、不运行新 Test。
这是一项可复核的 Development 消融/筛选负结果，不是新的正式主表结果或 SOTA 证据。

## 科学问题与预算

共同 parent 为正式 seed20260911 epoch1；两臂 fresh AdamW、训练 seed20261012，
64 updates × global batch128 = 每臂8192曝光，总128 updates / 16384曝光。
对照使用4096唯一原视觉组回放两次；扩展完整保留相同原4096曝光，
第二槽加入4096唯一新增组。每个 microbatch 原/第二槽交织，双 rank 均接触两类槽。

| Train source | Control exposures | Expanded exposures |
|---|---:|---:|
| CDDM | 4096 | 2048 |
| PlantExpertVQA | 4096 | 2048 |
| Agriculture-Vision | 0 | 1536 |
| BigEarthNet-S2 | 0 | 1536 |
| SICKLE | 0 | 624 |
| WHU-Hi | 0 | 400 |
| Total | 8192 | 8192 |

Qwen2.5-3B + token-only residual MoE continuation；仅 bridge/LoRA/MoE 可训练，
不解冻 top decoder；BF16；bridge/LoRA LR1e-5、MoE LR1e-4；
AdamW betas(.9,.999)、eps1e-8、weight decay.01；clip1.0、router noise0。
GPU1/GPU5 DDP，microbatch2/rank、accum32、world2。
这是曝光量/更新数匹配，不是 token/FLOPs 匹配。

## 训练前契约修订

实际审计发现新增 Agriculture-Vision 的768条 taskID2/3 对应 anomaly tasks，
与正式 health/disease ID 语义不同；仅屏蔽数值越界不够。
视觉 Stage1B/DOFA parents 与 modality 空间兼容，不需要重建视觉缓存。
文本编码算法相同，但 raw/formatted 问题输入不同，辅助对比损失会消费该差异。

因此在任何新轮 optimizer update 前单独注册两臂共同修订：
auxiliary_weight=0，language-only objective；新增源全部4096 task ID 置为缺失，
原 canonical ID 保留；不扩模型 tensor topology。
本轮两臂内部数据对照有效，但不能把它与上轮 aux=.2 的结果作为完全相同目标的
跨轮因果对照，不能把变化单独归因于回放、去错标签或关闭辅助损失中的某一项。

## 开发集结果

固定104条 Development，dataset/task/mode 分层每格cap4，seed20260920。
Primary：所有答案模式的 macro dataset-task Token F1；
paired bootstrap2000、seed20261013、strata(dataset,task_category)。

| Arm | Primary Token F1 |
|---|---:|
| Control | 0.219460 |
| Replay-protected expansion | 0.213042 |

Expanded − Control = **−0.006417679863098574**。
95% CI **[−0.047491106666161555, 0.03200733629754722]**；
两侧 bootstrap p **0.7386306846576711**。
CI 包含0；不支持可靠提升，也不能据此证明两方案等效。

| Preregistered condition | Outcome |
|---|---|
| Gain ≥ .02 | FAIL |
| Paired 95% CI lower > 0 | FAIL |
| CDDM / Plant drop ≤ .02 | FAIL（Plant −.026157） |
| Every answer-mode drop ≤ .03 | FAIL（short −.030803） |

Dataset Token F1 differences：AgroInstruct −.049667、BigEarthNet-S2 +.017360、
CDDM +.000185、EarthVQA +.008132、PlantExpertVQA −.026157、
SICKLE 0、WHU-Hi-HongHu −.031250。
Answer-mode differences：generation +.003946、short −.030803、choice 0、
numeric −.006818、numeric_range +.125000。
局部分层变化不构成整体晋级理由；本实验不报告这些小格为独立显著发现。

## 训练诊断（非有效性指标）

| Arm | Mean LM loss | Last batch LM loss | Max preclip norm | Clipped updates | Runtime s | Input visual tokens |
|---|---:|---:|---:|---:|---:|---:|
| Control | 1.551932 | 1.246076 | 21.028578 | 64/64 | 1030.247 | 1605632 |
| Expansion | 1.620527 | 1.082767 | 64.178528 | 64/64 | 761.795 | 2042144 |

扩展臂最后一批 loss 更低，并未转化为整体开发集增益。
不同 mixture 的最后批次 loss 不能用来替代配对效果评估。

## 工程执行与恢复链

训练完整退出0；没有失败训练更新、额外训练曝光或训练重跑。
原 pipeline 绑定命令遗漏 --checkpoint 参数，停止于纯 CPU checkpoint-binding。
显式绑定后的第一遍评估保存 control104预测，但在汇总处因未导入 balanced 名称失败。
两个失败状态和日志均保留，没有伪装成成功。

v2 包装入口只给 sealed evaluator 显式提供同一个评分模块；原 evaluator 和 scorer
未修改。保存 control104进度副本后恢复，复用已完成对照预测，仅补 expanded104。
v2 最终退出0，result104×2，原门槛、cohort、checkpoint不变。
恢复配置均明确 additional_training_updates/exposures=0。
不要重新启动旧训练 pipeline；原直接 evaluator run 含已知缺失名称，
实际成功入口为 `scripts/evaluate_agrimoe_replay_protected_dev_recovery_v2.py`。

## 证据范围和论文表述

- 104 Development 样本已多次用于筛选，不是未消费独立确认；bootstrap 为条件性探索。
- cohort 不覆盖 Agriculture-Vision，不能报告该源直接效果提升。
- 单 seed、短 continuation，不替代正式三-seed Test 的 mean±std。
- 此结论拒绝当前配方，不证明“更多优质训练数据无效”。
- 模型为3B AgriMoE路线，不能与7B Native Dense+LoRA 混称。
- 正式 Test 主表仍使用原完成报告；本轮没有新正式 Test 性能证据。
- 不读取 PlantDoc confirmation references；受保护 Native400 文件只做字节哈希校验。
- 混合光谱缓存可能反序列化其他分区，但只索引/forward Development；不称未反序列化 Test。
- 既有内容隔离 audit 作为来源证据；未新增近重复内容审计，不能虚称全面清除了近重复。

推荐论文描述：

> 在固定更新数和训练曝光预算下，我们对比原任务回放与保留原任务曝光的新增多源数据。
> 两臂使用共同初始化与相同语言学习目标。在重复使用的104样本分层开发集上，
> 扩展方案未表现出可靠整体收益（macro dataset-task Token F1差值−0.0064；
> paired 95% CI [−0.0475,0.0320]），并未通过预注册的继续门槛。
> 因而我们不将该方案晋级为正式模型；该结果仅用于开发筛选与消融分析。

## 关键资产

- 科学注册：`configs/development/agrimoe_replay_protected_pilot_20261012_v1.json`
- 训练目标修订：`configs/development/agrimoe_replay_protected_objective_amendment_20261012_v1.json`
- 评估绑定：`configs/development/agrimoe_replay_protected_development_20261012_v1.json`
- 恢复注册：`configs/development/agrimoe_replay_protected_evaluation_resume_20261012_v1.json`、`_v2.json`
- 数据/训练/开发输出：`outputs/agrimoe_replay_protected_{data,pilot,development}_20261012_v1`
- 契约与恢复证据：`outputs/agrimoe_replay_protected_contract_20261012_v1`
- 结果 SHA256：`2f9d834a1a34c4785be611198aecc309d93857426fbc26693001a251bdb4e844`
- 完成独立审计入口：`scripts/verify_agrimoe_replay_protected_result.py`

正式 aggregate 保持 SHA256
`490b66dceb761ed8ed481c6fe9836c411343cac7affb24f3a376c92108c10dbf`；
Native400保持 SHA256
`9d569a58391ed10a845279da6952302e5099ed676ae622dd526cf209faa26a36`。
独立核验已生成 `completion_audit.json`，状态 COMPLETE。
逐样本纯 scorer 与独立实现的2000次分层配对 bootstrap/gates全部复算一致，
两 rank 完整128步、checkpoint最终参数哈希、共同parent、任务mask、恢复链、
control104预测保留以及 sealed/protected资产均通过核验。
最终联合回归 **194 passed**（14个依赖弃用 warning）；
测试报告：`outputs/agrimoe_replay_protected_development_20261012_v1/verification_tests.xml`。
证据清单：`outputs/agrimoe_replay_protected_development_20261012_v1/paper_evidence_manifest.json`。
