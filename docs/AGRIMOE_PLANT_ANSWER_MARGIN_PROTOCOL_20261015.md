# 植物专用参数库：同图答案辨别探索协议

状态：本轮forward前固定的探索性协议，使用已消费Development，不是独立确认协议。正式Test与Native references不参与。

## 假设与唯一因素

此前任务隔离恢复了parent植物能力，但没有超过parent，也没有解决主导答案集中。本轮检验：相同均衡Train与植物专用参数库下，同图正/负答案排序是否比普通语言监督提供额外收益。

- `plant_ce`：正确答案的sample-balanced语言损失，加正确forward的MoE正则。
- `answer_margin`：上述损失加 `0.1 * mean(relu(0.1 + correct_per_sample_LM - negative_answer_per_sample_LM))`。
- 两臂都执行负答案forward；control无负分支梯度，candidate保留梯度。负forward的MoE正则不加入，没有重置每个forward的随机种子。
- 相同forward/曝光/更新数，不是相同backward FLOPs。训练只改变植物参数库；非植物任务继续使用旧adapted参数库。

## Train选择

从已有23999条Train中选择，不从Dev标签选样；两个来源均只取公开task1、what/which开放问题，且答案符合预先固定的单词植物名或叶片句式。正标签保持原样。

每来源8个literal实体，每实体4个训练视觉组和1个probe视觉组，合计64Train、16probe；来源内部均衡。实体与样本按固定seed的SHA排序，不按模型正确率挑选。Train/probe视觉组及视觉tensor hash不重叠，缺少合格数据立即停止，不放宽规则重采样。

实际CPU选样已通过：

| 来源 | 固定选中实体 |
|---|---|
| CDDM | rice, potato, corn, grape, strawberry, cherry, peach, tomato |
| PlantExpertVQA | cherry, apple, corn, litchi, strawberry, orange, soybean, peach |

负答案使用同source、同形式、下一个选中实体的原始Train答案，donor只来自64Train，probe不成为训练donor。图像、问题、task与ID保持目标样本不变。此筛选不是新增标签别名或分类学标注审计，不把所有不同词串都当成不同物种。

probe仅排除于本次更新，并非此前parent未见数据，也不是独立确认集。两个来源的开放问题/答案形式有限，不能自动外推到所有植物识别格式。

## 诊断门与固定训练

先对parent在同80条Train/probe执行正确图自由生成与正/负答案NLL，在16probe额外执行零视觉/错配视觉正负NLL。

- 数据合同完整、所有loss有限，且64Train自由生成EM小于0.90，才执行以下固定两臂训练。
- 若Train EM已至少0.90，停止新增训练，交付诊断结果；不因为Dev分数另换门槛。
- 任意forward失败不自动重跑、不加预算。

每臂从同fixed parent初始化，64updates，micro2×accum4=effective8，64Train重复8轮共512正曝光与512负答案forward；fresh AdamW、all bridge/LoRA/MoE LR1e-4、WD0.01、betas(.9,.999)、eps1e-8、clip1、seed20261013。Stage2辅助权重0、router noise0、无warmup；training capacity1.25、eval2。固定final64，不挑最佳epoch。

每臂最终再复测相同80Train/probe的自由生成与正负NLL；这些结果仅解释监督是否学会，不选择checkpoint或追加训练。

## Dev生成与封存

原256条已消费Dev，其中植物task1为43条（CDDM22、PlantExpert21）。只执行包含植物任务的原始完整batch2，共22批/44个上下文样本；不拆mixed-task batch。

parent、plant_ce、answer_margin分别执行correct、zero_visual、wrong_visual三条件，共9组，实际生成44×9=396条上下文结果，收集每组43条植物预测。zero仅清零visual tokens，不声称彻底删除所有视觉元数据；wrong只依据公开ID/pair/visual hash/模态进行图像错配，不使用Dev答案，不保证一定换成不同物种。

完整系统的每份256条预测由43条新植物预测与213条旧adapted封存非植物预测组成。必须标记fresh/cached来源；不能将256条全部称为新生成，也不重跑无需变化的子系统。

所有9组植物raw、3组完整组合raw、provenance、初末small checkpoint、updates、prepare与诊断产物共同seal后，才提取Dev答案评分。parent正确图43条逐字核验旧结果；不复现则不得建议继续，不自动重跑。

## 门槛与解释

候选answer_margin必须同时满足：

1. 植物43条F1相对parent增至少0.05，相对plant_ce增至少0.02，且两项source分层paired bootstrap（2000次，seed20261013）的95%CI下界均大于0。
2. 每个source相对parent F1下降不超过0.02，植物整体EM不降。
3. 正确图F1分别比零视觉、错配图至少高0.02。
4. PlantExpert的标准化完整答案top1占比相对parent至少下降0.10，且其EM提升。更分散本身不算成功；该统计不是带分类学别名的物种准确率。

门槛只决定是否值得另行注册进一步验证，`promote`永远false。本轮CI未校正历史方案搜索，不支持独立泛化或SOTA声明。普通CE臂即使表现好，也不自动成为已通过独立确认的模型。

## 预算与资源

最大128训练updates、2048训练teacher-forced sample-forwards；Train诊断最大544 teacher-forced sample-forwards与240条自由生成；Dev396条真实生成，总自由生成上限636。诊断停止分支只报告实际已用预算，不能填满额。

GPU0继续使用用户明确授权的共享方式，完整UUID固定，启动至少24000MiB free，PyTorch allocator cap20GiB；不signal/终止他人进程。任何资源失败保留状态，绝不靠抢占他人任务推进。
