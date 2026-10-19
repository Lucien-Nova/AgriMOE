# AgriMoE 植物识别任务保持损失单因素实验

日期：2026-10-14。状态：训练/预测退出0、独立CPU审计PASS、预注册门槛FAIL；仅探索性Development结果，未晋级，SOTA尚未达到。

## 科学合同与预算

- 注册：`configs/development/agrimoe_task_retention_20261014_v1.json`；模型为AgriMoE Qwen2.5-3B、原连接器/attention LoRA/semantic residual Top-2 MoE，不是Native7B。
- 同完整epoch1 parent + regularizer-fixed checkpoint初始化；两臂bridge/LoRA/MoE均LR1e-4，全组9,243,657参数活跃。
- 唯一因素：candidate植物识别task1语言损失raw weight2，其余1；按全512Train平均raw weight **1.17578125** 归一化。control所有weights1/norm1，精确沿用原objective函数。MoE正则系数1、Stage2辅助权重0不改。
- Train视觉组数512（两源各256），task0..5数量90/90/78/85/84/85，其中task1 90条；Train ID及顺序逐条复用上轮，没有重复采样/额外曝光。
- 每臂64updates、micro2×accum4=effective8，一遍512曝光；合计128updates/1024曝光、0自动重跑/追加更新。
- fresh AdamW WD.01 betas(.9,.999) eps1e-8 clip1 BF16；seed20261013、无warmup/router noise0、training capacity1.25/eval2，最终64checkpoint，不挑epoch。
- 每臂256条已反复消费Development，统一formal prompt/task-only语义/greedy96 min2；生成答案sentinel，完整两臂prediction seal后才评分。评估scorer不做任务加权。
- GPU1完整UUID预检无compute apps/free>=30000MiB；没有干预其他用户GPU进程。

## 实际指标

宏F1=macro dataset-task，不可与外部188743条Test macro-task直接横比；植物识别为43条样本加权F1，非两dataset均值。

| 模型 | Macro Token F1 | Micro Token F1 | Micro EM | 植物识别F1 |
|---|---:|---:|---:|---:|
| parent | 0.412925 | 0.417435 | 0.140625 | 0.637209 |
| 本轮joint | 0.442625 | 0.447629 | 0.187500 | 0.573828 |
| task1语言损失weight2 | 0.438816 | 0.443711 | 0.160156 | 0.576412 |

| 比较（after−before） | Macro F1 gain | 95% paired CI | 最差task类别变化 | 门槛 |
|---|---:|---|---:|---|
| candidate−joint | -0.003809 | [-0.014948, +0.010309] | -0.037448 | FAIL |
| candidate−parent | +0.025891 | [+0.000367, +0.050931] | -0.060797 | FAIL |
| joint−parent（描述性） | +0.029700 | [+0.006158, +0.053277] | -0.063381 | 不晋级control |

Bootstrap按dataset-task分层配对重采样2000次，seed20261013；重复Dev上的条件/探索证据，非独立确认，不保证泛化。

## 逐任务增益（candidate−joint）

| 描述task0 | 植物识别task1 | 健康task2 | 疾病task3 | 症状task4 | 推理task5 |
|---:|---:|---:|---:|---:|---:|
| +0.025907 | +0.002584 | -0.037448 | -0.001912 | -0.013551 | +0.000795 |

## 结论与边界

- 植物识别相对joint只增0.002584（0.258个百分点），未恢复parent水平；相对parent植物识别下降0.060797。PlantExpertVQA::task1相对joint反而下降0.010582，相对parent下降0.164172。不能用合并任务小涨掩盖目标数据源未改善。
- 整体Macro F1下降0.003809，CI跨零；Micro F1下降0.003918、Micro EM下降0.027344（2.734个百分点）。健康task2相对joint下降0.037448，超0.02保护线。
- candidate相对joint及parent两项预注册门槛均FAIL；`continue_gate_passed=false`、`promote=false`；不扩大/不追加三seed/不消费确认集。
- 这项实验排除了该固定倍率配方，不能证明所有任务保持机制都无用，也不能归因数据总量不足、标签错误或架构根因。未扫3倍/4倍、未挑历史最佳control。
- 不再盲扫loss倍率/学习率。下一步建议先在Train与已消费Dev核验植物识别类别覆盖、答案合同和逐样本错误类型，再选择一个可检验的数据/监督修复；尚未执行该新审计或新训练。
- 本轮joint Macro F1 0.442625与历史control略有差异，只用本轮同初始化/同流对照判断候选，没有混用历史最佳分数；差异原因未定位。
- SOTA尚未达到，旧正式Test未重跑、旧权重/预测/协议未覆盖、Native refs未读取。

## 审计与实现

- 新旧联合135 passed（14项第三方依赖弃用warning）。独立auditor agent因服务capacity失败，主agent接管其两文件，使用既有独立scorer/bootstrap helpers，实际合同检查后才forward。
- 初始small checkpoint每臂实际保存并joint seal，与注册fixed parent643张量逐条相等；initial_small_fingerprint CPU独立复算。完整基座初始一致性及434冻结参数不变为运行时fingerprint记录，未声称CPU独立重验未保存完整基座。
- 每臂256个微批共512个加权语言loss公式独立复算，含不出现task1微批仍用fixed_train_norm；MoE正则保持系数1、raw task/weight/ID顺序及实际LR逐step核验。
- 1481项prepare直接输入hash及runtime代码固定；旧paper32/39/56、prior20、9保护资产实际hash与coverage通过；三paired指标/CI、两门槛独立复算一致。
- CPU审计不加载大cache、不forward/更新、不读Native/Test答案，仅对保护资产hash核验。
- 新入口：`scripts/tune_agrimoe_task_retention_v1.py`、`scripts/audit_agrimoe_task_retention_v1.py`及两对应tests。
- 所有输出：`outputs/agrimoe_task_retention_20261014_v1/`；完成后本轮GPU进程退出，GPU1释放，没有后台追加训练。
