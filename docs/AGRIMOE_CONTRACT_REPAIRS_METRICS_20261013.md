# AgriMoE 两项契约修复：指标对照

日期：2026-10-13。范围：已消费 Development，非独立确认、非正式 Test。

## 1. 真实开发集结果

同一冻结 checkpoint、同一有序 256 条开发样本，修复后在 GPU4 重新 greedy
生成。修复前复用上一轮 hash-bound、已封存的 `fixed/predictions.json`，不覆盖它。

| 指标 | 修复前 | 两项修复后 | 差值 |
|---|---:|---:|---:|
| Macro dataset-task Token F1 | 0.412925 | 0.412925 | 0.000000 |
| Micro Token F1 | 0.417435 | 0.417435 | 0.000000 |
| Macro dataset-task Exact Match | 0.138889 | 0.138889 | 0.000000 |
| Micro Exact Match | 0.140625 | 0.140625 | 0.000000 |

- 改变的预测：**0 / 256**。
- 配对分层 bootstrap：2,000 次，seed 20261013；宏 Token F1 差值 95% CI：
  **[0.000000, 0.000000]**。这是本 cohort 上预测完全相同的结果，不是对所有数据零影响的证明。
- 12 个 dataset-task 分组的 Token F1 差值均为 0。
- 本次 optimizer updates、backward、训练曝光均为 **0**；没有创建 optimizer 或保存新权重。
- 决策：`promote=false`；不能把本次修复写成真实开发性能提升或 SOTA 结果。

## 2. 分别修复了什么

### 候选首 token 评分的 padding 错位

`install_generation_repair` 左 padding 与原首 token scorer 的
`attention_mask.sum(1)-1` 位置索引不兼容。新 opt-in 修复仅在候选评分调用内
紧凑右 padding，并在 finally 恢复原 packer，不修改生成和训练。

**真实候选指标为 N/A，不是 0 分**：该固定 cohort 有 214 条 generation、42 条
short，没有公开合法单选合同。没有为了补分数造候选、换题或按答案重选。
因此，本次无法量化该修复对真实单选准确率的影响；也不把它当作 greedy 涨点原因。

### masked 视觉 NaN 的反向污染

原 projector 在投影之后才清零无效槽，NaN 无效槽能污染参数梯度，越界 padding
ID 还可能触发 embedding lookup 错误。新 opt-in 修复在投影与 lookup 前清零
无效 tokens/IDs；有效非有限 tokens 明确拒绝，有效越界 IDs 保持拒绝。

这是已复现的防御性正确性修复。正常 collator 的零 tokens/-1 IDs padding
没有因此改变有效输出；本次真实预测亦全部一致，**未证明真实缓存触发过这个缺陷**。

## 3. 工程故障注入指标（必须与真实 F1 分开）

以下是 CPU 合成 fixture，不是冻结 3B 的真实任务准确率：

| 缺陷复现指标 | 修复前 | 修复后 |
|---|---:|---:|
| 候选 batch/单样本排序不一致数 | 1 / 2 | 0 / 2 |
| 候选 batch/单样本最大 log-prob 绝对误差 | 5.056531 | 0.000000 |
| masked NaN 输入下非有限梯度参数数 | 8 / 9 | 0 / 9 |

故障注入中的 projector 前向在两种版本均有限；检查 backward 才暴露原缺陷。
合成 probe 有 backward 但没有 optimizer update。另有真实 tiny Qwen CPU 测试
验证批量/单样本候选分数在 1e-6 容差内一致，不把 tiny 模型结果冒充冻结 3B 结果。

## 4. 注册、预算与审计

- checkpoint：`outputs/agrimoe_regularizer_lifecycle_20261013_v1/fixed/checkpoint_final.pt`。
  先恢复正式 epoch1 parent 的完整 trainable topology，再覆盖上述 fixed 参数；
  核验参数名集合、shape、dtype 和逐 tensor 值。
- 注册：`configs/development/agrimoe_contract_repairs_20261013_v3.json`。
- 实际 GPU UUID：`GPU-a680361b-b871-e0f3-0e03-2e317749d1b6`（GPU4，隔离为 cuda:0）。
- micro batch 2；greedy max/min new tokens 96/2；eval MoE capacity factor 2.0。
- 五份预测联合 seal 后评分：greedy before/after，以及三份合法空 candidate 结果。
  candidate metric/paired comparison 为 null，并显式记录 N/A 原因。
- 回归：**42 passed，1 skipped**；跳过的是 CUDA fp16 attention 专项，最终回归强制 CPU。
- 结果：`outputs/agrimoe_contract_repairs_20261013_v3/result.json`。
- 独立复算入口：同目录 `audit_recompute.py`，不加载模型或 cache。
  核验 seal、ID/预测配对、逐行 F1、micro/macro EM/F1、独立 bootstrap、九项保护资产、
  上一轮 20 项证据哈希；审计结果见 `completion_audit.json`。

完整保留失败尝试：v1 prepare 因无合法 choice 拒绝，0 GPU forward；v2 因 GPU0
被其他任务占用而被资源门槛拒绝，0 GPU forward；v3 改绑空闲 GPU4 后退出码 0。
没有干预其他用户进程。CPU probe 首次因脚本搜索路径缺少项目根而失败，设置
`PYTHONPATH=.` 后完成；没有生产训练失败或自动重训。

正式三 seed Test 没有重跑；Native 400 预测、正式权重/预测/协议和旧证据不覆盖；
本轮没有读取 Native confirmation references。

## 5. 今后的修复交付规则

每次修复交付至少包含：

1. 修复前后指标表：F1、EM（任务需要时加对应指标）、绝对差值。
2. checkpoint、样本数/ID、数据 split、解码及 evaluator 的一致性绑定。
3. 可以隔离时逐项对照；不能隔离或没有合法样本时明确 N/A，不能伪造改善。
4. 配对置信区间、逐任务退化、预测变化数，以及训练更新/曝光/资源预算。
5. 原始预测 seal、复算审计和保护资产核验；先封存新预测再评分。
6. 如实写明零收益或负收益；工程正确性不等于性能改善，已消费开发集不等于独立确认。

本次结论：两个可复现契约缺陷已修复，正常开发集无收益也无退化。下一项优化应
定位真实视觉利用/生成契约的瓶颈，不为这两个边界修复盲目追加训练。
