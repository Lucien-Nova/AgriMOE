# 三seed续训退化的离线诊断

PR #30的均匀续训未能复现seed20261053的收益。本轮使用三个seed已经封存的
Train/Development预测、实际训练receipts和本地tokenizer，检查格式、内容匹配、
训练曝光、原答案/EOS目标与prompt合同；不构建模型、不做forward或训练，
不读取Test/Native，也不产生替换正式实验的新分数。

诊断入口：`scripts/diagnose_agrimoe_sft_regression_v1.py`。
注册：`configs/development/agrimoe_sft_regression_diagnosis_20261103_v1.json`。
运行源码提交`af1eccb`，输出`outputs/agrimoe_sft_regression_diagnosis_20261103_v1/summary.json`。
Git仅保留精选标量、计数与hash，原始预测、references、token IDs与权重留在原地。

## 合同检查

- 三seed共24,576条实际训练曝光，其原答案token（上限256）及EOS全部一致。
- 72个seed×task×baseline/final主分数精确复现原审计（容差1e-12）。
- 13,698条生成prompt哈希与缓存样本的一次正式格式化一致，baseline/final输入一致。
- 三seed的Development顺序、references、answer_mode一致；cache仅有Train/Calibration。
- 全部768个训练step触发clip1，clip前平均norm分别为4.88/4.66/4.55。
  裁剪本身不构成数值故障，也不能据此认定学习率过大或唯一退化根因。

## Plant task1：不能把主要损失归结为啰嗦

| seed | 主指标前→后 | 答对转答错 | 答错转答对 | 丢失正确项：其他不匹配/参考span带额外词 |
|---|---:|---:|---:|---:|
|20261052|47.40%→32.81%|38|10|32 / 6|
|20261053|45.83%→48.44%|20|25|19 / 1|
|20261054|49.48%→42.71%|30|17|30 / 0|

task1在三seed的baseline/final均无空输出、生成达到96次LM调用或重复trigram。
seed52平均规范化词数1.81→1.84，seed54为1.13→1.27；大量输出仍很短。
这些证据不支持以更短输出作为主要修复。`other_mismatch`只是文本分类，
包含类别选择错误、别名或其他表达差异，不能代替逐项语义判断。
`reference_span_with_extra_tokens`也不等于内容正确，例如否定句可能包含参考短语。

seed52/53的最大相同预测占比上升，但seed54下降，不能宣称三seed发生一致模式塌缩。
具体类别文本不纳入Git。类别/物种选择偏移与参数更新干扰仍是待检验假设。

## `short`不是统一的一两个词标签

Plant task1的2000条Train标签平均1.736词、2.707 tokenizer tokens；
task2同为short模式，但平均13.3395词、17.512 tokens，最长37词、50 tokens。
这是现有任务和标注合同，不直接证明标签错误；也意味着不能擅自截短标签、
降低全部short任务生成上限，或把完整参考答案后的额外文字与标签本身的长句混为一谈。
task2也未碰到生成上限；seed52/54丢失的9/18条正确项均为其他文本不匹配。

## 配比与监督

|seed|Plant曝光占比|task1曝光|task2曝光|CDDM task2曝光|
|---|---:|---:|---:|---:|
|20261052|50.15%|690|683|691|
|20261053|49.69%|697|663|717|
|20261054|49.82%|666|716|697|

各任务Train池约2000条，各seed取8192条不重复曝光。没有Plant来源严重欠采样证据。
这里的曝光只代表续训流；不把训练CE按不同样本划分的四个分段当作配对学习曲线。
CDDM task2的Token F1在三个seed分别下降4.45/1.72/2.58个百分点，
且也没有生成上限或重复信号，说明问题不只影响Plant短答案。

## 下一轮方案：冻结视觉路径的匹配对照（草案）

保留续训前direct residual checkpoint+min1作为参考，不挑提升seed。
首先按固定seed顺序使用20261052进行一个有预算的对照；通过后才另注册其余seed。
比较同一short+replay流上的完整更新与LoRA-only，唯一臂间因素是可训练参数范围：

- control：bridge+LoRA+direct residual；candidate：仅LoRA，bridge/residual冻结。
- 两臂相同初始化、fresh AdamW、CE+.1原语义项、micro1×accum32、128更新/4096曝光。
  shared LR1e-5、residual LR1e-3沿用原合同；不同时搜索LR。
- 每批16 CDDM、Plant task1/2各4、Plant task0/3/4/5各2。
  CDDM占50%，short占25%，其余Plant占25%；每臂内部不重复，基于Train元数据采样。
- 原答案与EOS、prompt、scorer、greedy/min1/max96和固定最终checkpoint保持不变。
  LoRA-only时视觉语义辅助项对冻结视觉路径不产生梯度，这是更新范围变化的后果；
  不把结果解释成独立的辅助损失因子实验，也不声称参数/FLOPs匹配。
- 共同baseline一次、两臂final各一次，共6849条Development生成；训练8192次曝光/反传。
  该方案相对历史配方同时采用新的共同采样和较小共同预算，因此只能用两臂比较
  解释更新范围，不能分别归因采样收益或预算收益。
- candidate须相对baseline和control都总体macro不降、micro不降、Plant主指标增益≥.02、
  short不降，且每个CDDM任务退化不超过.02；所有检查同时通过才考虑另注册复核。

CPU采样模块`scripts/agrimoe_short_sft_plan_v1.py`已验证三个seed样本池均足够，
每臂4096条唯一Train曝光；有序身份hash记录在`next_plan_cpu_summary.json`及精选结果中。
**这只是CPU检查过的采样与实验设计，训练worker/审计入口尚未实现，具体GPU尚未绑定，
不是可以传给历史worker执行的注册，也没有启动新训练。**
控制仓库保存`plans/agrimoe_lora_retention_sft_20261103_v1_draft.json`，执行关闭。
后续实现与GPU冻结应使用独立实验PR，不能将本诊断PR冒充训练执行入口。

## 验证与限制

26项相关CPU测试通过，覆盖样本/trace错位、hash漂移、目标/EOS异常、非有限loss、
CPU范围、只读元数据采样、唯一性、准确配比、seed确定性和样本池不足。
Ruff、py_compile与diff检查通过。完整CI未核验。
本轮用已消费Development诊断，不是独立确认；没有唯一根因、语义正确率或SOTA结论。
达到生成上限只表示上限信号，已有trace无法精确恢复EOS停止原因。
