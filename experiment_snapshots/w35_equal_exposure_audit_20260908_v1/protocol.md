# AgriMoE 等曝光梯度累积对照与完整监控输出协议

> 训练于2026-09-08 15:21:25（UTC+8）实际启动。本说明于15:50后补写；训练设置此前已由JSON/SHA注册。本说明中的输出筛选在新快照生成式输出评估之前声明，不能追溯声称15:21前已经注册全部输出代码。

## 1. 问题与历史依据

[数值失败诊断](../w35_numeric_failure_audit_20260908_v1/report.md)发现：旧低LR第10步只有40次样本曝光，其中numeric 3条、range 1条。固定320次曝光排程下，accum4的80次更新中57次没有numeric、67次没有range；accum32的10次更新都覆盖这两种模式。

本实验检验**相同训练曝光下，较大的更新分组是否减轻任务间输出退化**。不是证明某个batch普遍最优，也不是纯梯度噪声的因果隔离：优化器更新、裁剪次数自然不同。选中fit缺失部分数值标签、区间多数类不平衡，本次均未改变。

## 2. 已冻结训练对照

| 项目 | accumulation_4 | accumulation_32 |
|---|---:|---:|
| micro-batch | 1 | 1 |
| 梯度累积 | 4 | 32 |
| 最多优化器更新 | 80 | 10 |
| 最多样本曝光 | 320 | 320 |
| CE检查/快照曝光 | 64/128/192/256/320 | 同左 |

两组从相同完整父权重链重新构建，使用同一320个唯一Train ID的不放回顺序。两组最多合计640次曝光/90次更新，而不是640个不同样本。固定1449 fit、332历史Train-monitor、52 fit-probe；fit/monitor图像组无交叉。使用相同format_aligned目标、seed、损失、模式权重、AdamW、weight_decay=0、clip=1，不线性缩放学习率、不改采样。

两组实际优化器均为低LR：summary `2e-5`；bridge/residual/expert_adapter各`2e-6`；LoRA `1e-6`。配置中保留的旧`train_phase`模板不是实际高LR运行声明，以`conservative_learning_rates`、CPU phase和逐更新日志共同核验为准。

原CE守卫算法和阈值不变：相对best的macro task/mode gold CE改善至少1%，content CE不恶化；相对step0的global/各模式gold/content CE不超过`max(0.02, 10%)`退化容限；global退化或连续两次不合格则停止。**本次两组共同监控间隔为64曝光，旧实验是40曝光，不能把旧末步当作本轮等价对照。** 每个边界快照均保留，包括CE拒绝的快照。

训练注册：`../../configs/formal_comparisons/stage3/w35_equal_exposure_gpu2_v1.json`。

- 配置SHA：`d84d9a7e74c933fcc4580b15010c3e1969a5727e55aad86c80334f8ab989c25b`
- CPU审计SHA：`7aa85751d370f253348ac23b6120377f3933913f9875b8b1bff8e24ee802342a`
- Train pack SHA：`12542c25a6828ca7847ab8507047b09dadb361a1aa21e93779c0d6f59cd9b30e`
- 启动身份：`../../logs/w35_equal_exposure_gpu2_20260908_v1/launch.json`，PID3041929 / start_ticks338372230。

## 3. 后续完整输出：不按CE或输出分数挑案例

等两组真实终态及进程退出后，绑定result/completion、原始训练日志、CE历史及报告、清理记录、全部快照索引的真实SHA，另建输出注册。必须重放原CE守卫和最终best选择，不能覆盖拒绝决定。

案例集合只能是：**父模型 + 两组实际共同达到的每一个正曝光边界快照**。即使某个快照CE不合格也照常完整报告；不比较不同末步，不只跑最好的样本或模式。最多11个案例×332=3652个样本请求。

- 固定332历史Train-monitor / 22个dataset×task_category组，非独立验证集。
- 相同matched缓存visual_tokens及完整公开输入计划；不是本次在线原图骨干重训。
- 固定`aligned_native`候选字面形式、顺序和解码预算：generation96 / short32 / choice4 / numeric16 / range16 tokens。
- 每案例239次generation API + 93次candidate-score API。样本请求数、API调用数不等于底层自回归forward总数；后者未计量。
- 每个快照必须包含全部393个FP32张量/7,217,071参数；先证明两个step0逐值相同且等于完整父模型，再对每案例精确加载全部393张量，不按角色/任务混权。
- 所有案例、全部332条无reference原始输出保存并形成SHA屏障后，才附加reference计分。父模型逐条输出及全部原scorer指标必须重放；候选分数容许误差仅为既有`1e-6`重放容差，不修改评分公式。

## 4. 指标与事前输出筛选

每样本主分：generation使用token F1；short/choice/numeric/numeric_range使用原parser后的task-correct。数值/区间仍按既有字符串exact，无新增容差。先在dataset×task_category内平均，再对22组等权得到macro；**CE用的task/mode分组与输出macro的22组不是同一个聚合口径。** 分模式和分数据集分数是各自样本平均，另报所有22组差异及错误转移。

全部快照相对父模型的工程筛选固定为：

1. macro严格提高；
2. short不降；
3. generation F1不降；
4. 任一答案模式下降不超过0.02；
5. 任一数据集下降不超过0.03。

此筛选只决定是否值得另行登记完整Development，**不等于最终验收**。进一步要求候选是该arm终态由原CE守卫选出的唯一best，且此best位于双方共同曝光集合、工程检查通过；其他CE拒绝/非最终best快照即使输出较好也不能据此晋升。若best不在共同集合，本轮不从非共同末步补挑候选。全部共同曝光另报accum32−accum4成对差异，不从不同曝光拼结论；无自动winner、无自动训练或权重替换。

历史monitor反复参与开发；choice只有4条，EarthVQA numeric16条中15条参考为0，不把常数预测得分当作可靠计数能力。任何正向信号仍须完整Development验证。

## 5. 资源与衔接

仅GPU2 UUID `GPU-dbb4587e-0877-e8d9-dd1c-a1745db5d1f0`，allocator45%，启动空闲至少24000MiB，运行至少3072MiB。唯一允许共存的是原LLaVA PID2967649/start_ticks338166934/script `scripts/run_external_track_b_test.py` /job `llava_20260911`。

输出阶段必须在训练PID退出后单次启动；训练失败或任何来源/资源检查不通过则不启动，不自动重试、减预算或停止别人。新计算PID不在白名单时，本实验保护性失败。外部任务不改、不读取其Test分数参与AgriMoE调优。

## 6. 最终交付范围不变

完整Development4867条/24组，RGB-common4683条另报；macro≥0.42、generation F1≥0.4174573135829538、short≥0.3894736842105263；相对W28 cross-fitted控制，任一模式下降≤0.02、任一数据集下降≤0.03。还必须冻结唯一完整权重链/运行/输入/解码配置，交付无标签推理入口、口径明确的报告和论文表格。小监控实验、CE下降或开训均不能代替这些要求。

本协议记录时两组训练尚未完成，尚无本轮完整生成输出分数；最终模型仍未确定。

## 7. 单次后台衔接实现（生成输出前补充）

`scripts/queue_w35_equal_exposure_outputs.py`按固定训练PID/start_ticks/完整命令身份等待退出，最长6小时，每30秒检查；等待超时不停止训练。训练必须产生正常终态，随后只按共同曝光索引（不读取输出分数择优）绑定真实SHA，使用排他创建方式生成`w35_equal_exposure_outputs_gpu2_v1.json`，再依次执行真实CPU预检、单次GPU输出、CPU终态报告。

此协调器始终隐藏GPU；GPU只对明确的输出子进程可见。训练退出后不另做资源等待/抢占，资源不足则失败留证；每阶段只执行一次，任何错误不自动重启、不降低预算、不扩大共存名单。输出与报告代码/测试、原复用推理loop和评分分析helper、本文协议均先绑定到独立followup请求的SHA中。报告逐项重算全部case原scorer指标及22组差异、原CE最终best资格与工程筛选，保留所有失败项，无自动winner或模型替换。

训练终态前编写的衔接请求只是固定未来执行方式，不是假造训练completion或提前宣称快照效果；真实输出配置SHA和启动PID以之后的注册/launch记录为准。

16:06实际检查补充：accum4完成320曝光/80更新并释放model对象后，训练进程内allocator仍有17,039,360 bytes allocated / 153,092,096 bytes reserved。原冻结训练守卫要求model对象回收、冻结参数和persistent buffers不变，并未要求每arm allocator归零。输出准备稿曾额外要求零字节，现于注册前修正为保留并校验实际非负计数、明确区分“model回收”与“进程内所有tensor归零”，不伪称零残留；输出协调器仍必须等待**整个训练PID退出**，再按原GPU空闲显存门槛启动独立输出进程。原训练、CE守卫、资源阈值均未更改。
