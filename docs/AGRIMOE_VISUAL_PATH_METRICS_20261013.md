# AgriMoE 冻结视觉路径：第一阶段结果

日期：2026-10-13。状态：COMPLETE / AUDIT_PASS，GPU4，0 optimizer updates，0 backward。
沿用已消费256条双源Development；三臂全部生成/探针联合seal后评分；不是独立确认或SOTA。

## 三臂指标

| 条件 | Macro dataset-task Token F1 | Micro Token F1 | Micro EM |
|---|---:|---:|---:|
| 正确视觉 | 0.412925 | 0.417435 | 0.140625 |
| 零视觉（保留mask/模态身份） | 0.411578 | 0.416019 | 0.136719 |
| 同dataset/modality错视觉 | 0.409545 | 0.414118 | 0.140625 |

配对宏F1：correct−zero = +0.001346912，95% CI [−0.002940538, 0.005520233]；
correct−wrong = +0.003379669，95% CI [−0.001339982, 0.008190607]。
Bootstrap2000，seed20261013，dataset-task分层。两条CI均包含0，不证明有可靠视觉收益，
也不证明三条件等效。生成变化69/256（zero）和85/256（wrong）。

## 路径测量

以下为全cohort描述性均值，不是因果门槛或故障判据：

| 正确 vs 替换视觉 | 零视觉 | 错视觉 |
|---|---:|---:|
| 原始视觉有效token均值 relative L2 | 1.000000 | 0.914680 |
| Projector有效token均值 relative L2 | 0.115151 | 0.091340 |
| Q-Former有效槽 relative L2 | 0.069315 | 0.056978 |
| Query输出投影有效槽 relative L2 | 0.057809 | 0.047795 |
| Decoder前缀有效槽 relative L2 | 0.051813 | 0.042944 |
| 原始首token分布 JS（nats） | 0.002801 | 0.004108 |
| 原始首token argmax变化 | 3/256 | 4/256 |

正确视觉：24个有效prefix槽；视觉prefix RMS均值0.645633，文本embedding RMS均值0.022383，
样本ratio均值28.845822。不同层的relative距离不能直接解释为线性“信息保留率”，
prefix/text RMS差异也不直接证明错误；decoder的norm/残差及训练分布影响解释。
首token分布来自未经RequireAlphanumericFirstToken处理的LM logits，不能冒充实际生成概率。

结论：有效视觉信号传到了decoder，路径未精确断开；换图改变部分输出，
但可靠的正确视觉收益仍未证明。没有将这项现象宣称为已找到数据/视觉桥接根因。
后续检验“connector-only对齐是否比joint更新更稳健”这一单因素假设，不直接添加模块或缩放前缀。
既有W22H/W22M/W22O内部选择失败记录，不原样重跑这些模块。

## 执行与证据

- 256 donors同dataset/modality内一对一，pair与exact视觉tensor SHA不同；不按答案或预测重选。
- 同一regularizer-fixed checkpoint（正式epoch1 parent精确恢复后覆盖fixed参数）；正确臂精确复现原baseline。
- 768生成序列、768无答案LM探针；micro2；greedy96/2；eval capacity2.0；实际按进度日志执行。
- Inference批次以固定sentinel代替真实答案，task-only语义清理；没有reference-conditioned LM forward。
- 回归38 passed；独立audit复算三臂EM/F1、bootstrap、首tokenJS及query/prefix槽距离。
- 九保护资产、上一轮20证据哈希一致；正式Test未重跑、Native references未读取。

注册：`configs/development/agrimoe_visual_path_20261013_v1.json`。
入口：`scripts/diagnose_agrimoe_visual_path_v1.py`。
结果、原始tensor、seal、独立复算与审计：`outputs/agrimoe_visual_path_20261013_v1/`。
