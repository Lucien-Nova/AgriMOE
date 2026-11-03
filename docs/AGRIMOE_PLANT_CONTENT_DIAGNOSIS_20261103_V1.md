# Plant内容任务诊断与下一轮匹配采样方案

本轮在PR #32结束后检查现有Train/Development和三组封存输出，
目的为决定下一轮唯一训练因素，不修改标签、scorer、prompt、checkpoint或历史报告。
执行入口`scripts/diagnose_agrimoe_plant_content_v1.py`，源码提交`d1bf9b4`，
固定注册`configs/development/agrimoe_plant_content_diagnosis_20261103_v1.json`。
CPU执行通过，18个Plant任务×模型状态主分数与已审计报告精确一致（容差1e-12）。
没有模型构建/forward、Test/Native读取、独立确认或SOTA结论。

## 发现：不是普遍被96-token上限截断

|Plant task|模式|Train参考tokens均值/最大值|Dev参考超过96 tokens|baseline主指标|LoRA-only主指标|
|---|---|---:|---:|---:|---:|
|0|generation|40.12 /91|0/194|31.41%|30.72%|
|1|short|2.71 /40|0/192|47.40%|50.00%|
|2|short|17.51 /50|0/190|74.74%|77.37%|
|3|generation|34.82 /74|0/196|29.74%|30.37%|
|4|generation|46.11 /116|3/192|47.73%|47.80%|
|5|generation|43.65 /85|0/193|34.22%|34.65%|

Train共12000条Plant，task4有46条参考超过96 standalone tokens；其余任务为0。
所有Plant Train参考均不超过训练packing上限256。Dev共1157条，仅3条参考超过96。
独立tokenization的参考长度只表示潜在上限压力，不是实际截断证据或硬性分数上限；
现有生成trace也不能精确恢复EOS停止原因。不因此更改生成长度或标签。

## 词汇覆盖不足，不能直接解释为事实错误

|generation task|LoRA-only token precision|token recall|输出平均规范化词数|参考平均词数|基线→候选重复trigram计数|候选达到生成上限|
|---|---:|---:|---:|---:|---:|---:|
|0|36.30%|28.82%|26.32|33.16|4→2|1/194|
|3|37.41%|29.31%|19.27|23.39|2→10|0/196|
|4|51.06%|47.14%|31.19|33.39|33→51|13/192|
|5|37.46%|34.59%|33.93|34.03|13→16|3/193|

这些是原scorer规范化后的词袋覆盖，不是医学/农业事实或语义正确性审查。
输出比参考短不等于因果性“欠训练”，重复trigram可能是正常措辞，不能据此直接加惩罚。
四任务低覆盖且新增SFT收益有限，支持检验内容任务训练曝光分配，尚不证明缺知识或缺视觉信息。
视觉是否足以回答、具体事实和标注是否正确，需要审阅图像与问题或新的已注册机制对照；
本轮CPU文本诊断未完成这些语义判断，不把未判断项当已发现根因。

## 数据合同与覆盖

Dev问题合同在Train中出现的比例：task0为193/194、task3为195/196、
task4为182/192、task5为182/193；相同完整规范化答案出现数仅65/93/56/46。
同模板不等于同图像或同答案，也不意味着模型应直接记忆答案。
Plant Train/Dev ID不重叠，Dev的Plant精确缓存视觉hash与Train无重叠；
这不是pHash近重复审计，也不构成未消费独立确认。

Train有两个“同精确视觉、同规范化问题/模式/options”组存在不同规范化答案，
分别位于task2和task3。它们是待审阅的差异，可能只是措辞变化；
不据此清洗标签，不声称普遍矛盾，更不基于Dev答案生成新监督。

## 下一轮唯一因素：Plant内部生成任务曝光分配

保持两臂LoRA-only，bridge/residual冻结，从原seed20261052正式candidate起点开始，
不继续使用未晋级的LoRA checkpoint作为新的正式参考。两臂128更新、micro1×accum32、
4096条不重复Train曝光、fresh AdamW、LoRA LR1e-5及原CE/EOS/损失合同一致。
唯一臂间变化为Plant内部采样配额：

|每批32条|control：复现PR #32的LoRA臂|candidate：偏向generation|
|---|---:|---:|
|CDDM|16|16|
|Plant task0/3/4/5各自|2|3|
|Plant task1/2各自|4|2|
|每臂Plant generation总曝光|1024|1536|
|每臂Plant short总曝光|1024|512|

两臂Plant来源总比例仍为50%。选样只依赖Train来源/task与固定seed，
不根据答案长度、内容、Dev错题选择。CDDM每一次更新的样本集合一致；
control必须逐项复现PR #32的共同训练流，保持baseline+control精确重放条件。
不同目标答案长度会改变FLOPs，不声称计算匹配。
原标签、推理输入、scorer、prompt、greedy/min1/max96、最终checkpoint选择均不变。

CPU采样入口`scripts/agrimoe_content_replay_plan_v1.py`已在真实Train缓存验证：
两臂各128批/4096唯一曝光、CDDM每臂2048条且逐步集合相同、control训练流精确一致。
训练方案与hash保存在控制仓库`plans/agrimoe_content_replay_sft_20261103_v1_draft.json`。
它是非执行草案，不能传给PR #32的固定科学合同入口执行；新训练worker/审计适配尚未实现。

拟定预算不扩展：两臂256更新/8192曝光和反传，baseline+两个final共6849生成，
最多657504 generation LM forwards、15041 Stage2 forwards、单worker12小时、20GiB cap，
零自动重试/下一阶段。GPU尚未绑定，尚未启动训练。
候选需同时相对原baseline和LoRA control满足总体macro/micro不下降、Plant增益≥.02、
short不下降、每个CDDM任务下降≤.02；generation收益、重复与上限信号全部报告。
门槛不因上一轮差1.06个百分点而放宽，不把改善于退化control替代改善于原起点。

## 强基线与SOTA所缺证据

检查到的Qwen2.5-VL-3B/7B和LLaVA-7B native Development汇总各为192条旧子集，
不是本轮2283条同cohort/同训练预算对照。本轮只核查Git元数据和hash，不打开其原始预测。
不能用其数值减去当前Dev成绩作为公平差距，也不启动外部模型调用。
已有正式外部成绩保留用于对应Test比较，不用于本轮选样或调参。
后续应单独注册当前同cohort强基线，并在合法Train上比较同预算适配；
若这轮内容采样仍无可靠收益，应优先核查视觉/底座而非无限继续加训。

## 文件与验证

`experiment_results/agrimoe_plant_content_diagnosis_20261103_v1_result.json`保存精选统计、
全部任务摘要、来源审计hash、强基线元数据及真实采样证明；完整分层聚合在本地ignored outputs。
逐样本问题/答案、预测、visual hash和token不上传Git。39项相关CPU测试通过，
包括原scorer分数复现、合同对齐、词袋重复计数、边界长度、split/ID/trace拒绝、
CPU零forward边界和只读元数据采样。Ruff/py_compile/diff通过，完整CI尚未核验。
