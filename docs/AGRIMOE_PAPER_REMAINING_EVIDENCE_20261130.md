# AgriMoE 投稿证据核对（2026-11-30）

已完成的固定权重结果见 [v9 结果表](AGRIMOE_PAPER_RESULTS_20261127.md)。历史 Track B 三个种子的 retained Test 汇总（`outputs/agrimoe_track_b_formal_test_v1/aggregate_report.json`，原项目工作区）均核对了对应 seed 汇总的 SHA256，已单列写入稿件。历史 Stage 1 MSI 冻结探针、RGB–MSI 检索和 Stage 3 三种子 Development 重训对照均已有证据，不重复运行。v9 不沿用历史种子或等预算身份。

| 仍缺的证据 | 开跑所需的下一步 |
|---|---|
| 当前 25:75 配方的独立多种子训练 | 锁定同一个训练前父权重和同一训练流；新增 seed 注册。现有 `agrimoe_lora_balance_v2.py` 入口绑定单 seed 和历史注册，不能把 v9 权重复制成其他 seed。优先在现有 development 口径审计新 seed，再决定是否有独立评测可用。 |
| 当前架构的 Dense / Standard Top-2 / Semantic Top-2 重训对照 | 登记同一训练前父权重、样本曝光、更新预算和匹配的 Development 评估。历史 `stage3_revision2_formal_v1` 是另一个配方的 Development 结果；v9 推理干预也不能代替重训。 |
| 独立确认与官方原生指标 | 先验明候选未消费的官方切分、原生标签/评分器、去重边界和题型覆盖。已有 retained Test 不重新命名为独立确认。找不到官方支持的口径时保留统一评分器标签。 |
| 像素级鲁棒性、缺模态和完整效率对照 | 冻结变换强度、各模态适用样本、同硬件对照和测量边界；已有缓存特征干预、单模型延迟与显存另行报告。 |
| 专家评价 | 需要真实专家、盲评题目、独立评分及一致性统计。 |

截至本次资源核对，八张卡均有其他用户计算进程，未启动新的 GPU 任务。上面的运行准备与 v9 的完成状态分开记录；没有可直接复用的、针对最终 v9 配方的完整多种子或重训消融注册。
