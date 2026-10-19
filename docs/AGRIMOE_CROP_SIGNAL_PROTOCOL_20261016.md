# Train-only 植物信号定位协议

状态：首次诊断 forward 前注册；无训练、无 Development/Test 新 forward、不读 Native references。

## 目的与既有证据

旧256条视觉探针已证明视觉变化能够传至 decoder，不能原样重跑或宣称物理断链。
上轮植物专用64步更新降低整答案NLL但未学会均衡Train识别。本轮分开检查表示可读性、
物种词损失与整句损失、封闭候选排序与开放生成，缩小原因范围，而非继续试训练方案。

## 数据和模型

- 使用上一轮已经固定的 `agrimoe_plant_answer_margin_20261015_v1/pack.pt`：64Train和16probe，
  两source各8literal实体，各实体4Train+1probe，所有正标签原样。
- probe仅排除于上一轮新更新，并非parent未见数据，也非独立确认集。
- 比较同fixed parent与失败的final64 `plant_ce` 两套小checkpoint；不再跑margin臂。
- 每次forward前task-only语义清理，图像探针和自由生成的answer换成sentinel。
- 所有样本按原pack次序、micro2，eval capacity2、router noise0，固定贪心96/2。

## 三类检查

1. **表示可读性**：64Train正确图与16probe的正确/零/错图，记录input_visual、projector、
   query_tokens、projected_queries、decoder_prefix的有效槽均值、prefix统计及无答案LM首token argmax。
   仅用64Train按source拟合8类余弦最近中心，在正确图16probe检查，不使用probe拟合。
   这是简单均值读出，不证明层中全部信息已保留/丢失，不是训练新模型或最终分类准确率。
2. **答案token诊断**：每source8个candidate答案直接取64Train原答案，每entity4条答案须相同。
   在16probe的正确/零/错图下，保留batch2对8候选逐一teacher forcing。
   tokenizer offset与原训练encode IDs必须精确一致；按literal实体唯一字符span提取所有相交token，
   分开存整答案平均NLL（含EOS）、物种词平均NLL、其余token平均NLL（含EOS）及逐token轨迹。
   物种词NLL以该候选前面的原答案模板/冠词为条件，不是自由生成概率，不增加别名或重写标签。
3. **排序与生成差别**：分别按整答案/物种词平均NLL做source内8选1，固定最小index打破平局，
   与相同16probe自由生成EM/F1对照。闭集排序准确率不能冒充开放生成成绩。
   正确图16probe自由生成逐字核验上一轮诊断输出，不能复现则标记，不自动重跑。

wrong_visual的donor固定为pack中每probe已经记录的negative_donor_id，来自64Train同source、
下一个literal实体。它不是独立物种学标注审计；zero仅清零visual tokens，保留mask/模态信息。

## 固定预算与失败规则

- 两bank，无优化器、无backward、无参数更新。
- 每bank64Train正确图+16probe×3图像条件：合计224次无答案LM sample-forwards。
- 两bank×16probe×3×8候选：768次teacher-forced LM sample-forwards。
- 两bank×16probe×3：96条自由生成；stage2合计416次sample-forwards。
- 不是992个不同样本，也不是训练新增992条。生成内部decoder调用次数不冒充此sample预算。
- 不按结果扩样/加checkpoint/追加训练。任何forward失败保留，不自动重试。
- 原始features、candidate_scores、generations、输入与state审计共同seal后才汇总；Train标签用于候选是本协议允许的。

## 解读边界

- 上游读出强而下游读出弱，只提示表示变换可能削弱此读出；不能仅凭余弦中心证明不可逆信息丢失。
- 物种词候选排序强但自由生成弱，提示条件评分与解码行为不一致；仍需后续受控实验才能确定修法。
- 整答案NLL改善但物种词/视觉收益不改善，支持“损失下降未转化为视觉物种辨别”，不据此宣布唯一根因。
- 图像引起变化不等于正确视觉产生收益；分开报告正确/零/错图排序、损失、EM/F1。
- 不设promote门槛，不做SOTA声明，不消费新Dev标签，不事后换物种别名或score。

## 资源

用户明确授权的GPU0共享，完整UUID固定；启动free至少24000MiB，PyTorch allocator cap20GiB。
不signal或终止其他任务。注册绑定代码、协议、checkpoint、来源pack与既有AUDIT_PASS。
