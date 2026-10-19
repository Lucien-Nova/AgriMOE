# AgriMoE 第二阶段：joint / connector-only 指标对照

日期：2026-10-13。状态：训练/预测/评分退出0，独立AUDIT_PASS；继续门槛FAIL，promote=false。
范围：同一256条已消费Development、greedy生成；非独立确认、非Test、非SOTA。

## 1. 指标优先

| 模型 | Macro dataset-task Token F1 | Micro Token F1 | Macro dataset-task EM | Micro EM |
|---|---:|---:|---:|---:|
| 冻结parent | 0.412925 | 0.417435 | 0.138889 | 0.140625 |
| joint：bridge/LoRA/MoE共同更新 | **0.448020** | **0.453263** | **0.183802** | **0.187500** |
| connector-only：仅bridge更新 | 0.404521 | 0.409005 | 0.134740 | 0.136719 |

预注册比较：

- connector-only−joint宏F1：**−0.043499557**，95% CI **[−0.065912540, −0.020255338]**。
  预测变化210/256，最大task category下降−0.191078；冻结LoRA/MoE策略未通过。
- connector-only−parent宏F1：**−0.008404087**，95% CI **[−0.023496872, 0.006198617]**。
  预测变化201/256，最大task category下降−0.039867。
- 判定：**不扩大connector-only配方，不做该配方三seed，不冻结成正式候选。**

事后描述性比较（不修改原门槛，不事后将control改名晋级）：

- joint−parent宏F1：**+0.035095469**，95% CI **[0.011013975, 0.058418087]**。
- Micro F1差值+0.035827955；Micro EM差值+0.046875（+4.6875个百分点）。
- 预测变化227/256。
- 这是本轮真实开发指标增益，区别于上一轮契约修复的0增益；但仍是重复使用开发集上的
  条件性探索证据，不能宣称独立泛化、最终模型或SOTA。

## 2. 为什么joint也不能直接扩大

joint相对parent的task category F1差值：

| Task category | 差值 |
|---|---:|
| visual_description | +0.035197 |
| plant_identification | **−0.064673** |
| health_assessment | +0.171829 |
| disease_identification | +0.063769 |
| visual_symptom_analysis | −0.008457 |
| diagnostic_reasoning | +0.015808 |

尤其PlantExpertVQA::plant_identification下降**−0.156236**，CDDM同任务上升+0.022727。
最大task category下降超过预先定义的0.02保护线；因此即便事后把joint按相同数值安全门槛
与parent比较，它也不通过。不能只展示总体均值而隐藏植物识别退化。

## 3. 预算、控制与执行

- 同一已训练parent：正式epoch1完整恢复后覆盖上一轮regularizer-fixed权重；非从零训练。
- 唯一实验因素：joint活跃bridge/LoRA/MoE，connector-only仅bridge。
  不加模块、不改prefix槽/架构；其他输入、优化器、学习率、objective、seed、流顺序相同。
- 每臂512个唯一Train视觉组，两源各256；micro2、accum4、batch8、64更新，一遍固定流。
  合计128 optimizer updates、1,024 Train曝光；没有失败训练更新、额外smoke更新或训练重跑。
- joint可训练参数9,243,657，connector-only为1,792,281；不称参数/FLOPs匹配。
- fresh AdamW，活跃组LR1e-4、WD.01、betas(.9,.999)、eps1e-8、clip1，BF16，无warmup。
- router noise0，训练MoE capacity1.25，生成评估2.0；sample-balanced语言loss+已修复MoE正则，
  Stage2辅助权重0；Train按同一formal prompt/task-only语义处理。
- 两臂均固定最终64步checkpoint，不按开发成绩挑epoch或追加更新。
- 两臂各256条预测联合seal后评分；parent参考为hash-bound历史封存预测，不覆盖。
- 主训练实际GPU1：`GPU-abd59f3c-32e3-aeca-8b87-94720edc5d25`，隔离为cuda:0。
  v1原GPU4预检遇其他任务而拒绝（0forward/更新）；v2仅变更硬件绑定，原科学预算不变。

## 4. 验证与补充分析

- 最终联合回归**72 passed**，12条依赖弃用warning；强制CPU。
- 独立审计验证两臂64步/512曝光/准确数据顺序，有限梯度及非零实际更新，fresh moments0，
  同初始化fingerprint，所有注册小checkpoint的key/shape/dtype，冻结LoRA/MoE逐tensor不变。
- 独立复算F1/EM、macro/micro、两项paired bootstrap（2000、seed20261013）与全部门槛。
- 保护九资产与旧20证据哈希一致；核验不加载3B基座，不做模型forward或大cache回放。
- 训练base参数不在小checkpoint中；审计不夸称对未保存基座张量逐tensor核验。
- 首次CPU审计因launcher文件名`exit_code`与审计约定`exit_code.txt`不同而停止；保留日志，
  从已验证exit0原文件创建同值兼容metadata后审计PASS；没有修改结果或重新训练/预测。
- 补充Train-only公共任务身份统计再次核验512个唯一视觉组。12个dataset-task格为36至48条，
  植物识别CDDM47条、PlantExpertVQA43条；不能简单把回退归因为该任务没有训练数据。
  此统计不使用答案，不证明类别/长尾覆盖充分；没有新增模型forward或optimizer update。

## 5. 四阶段决策与后续

第一阶段完成：视觉传入decoder但正确视觉收益CI包含0。
第二阶段完成：connector-only假设失败；joint有整体开发增益但植物识别退化。
**第三阶段未启动**：该配方继续门槛失败，不强行扩大/跑三seed。
**第四阶段未启动**：没有通过门槛的冻结候选，也没有已注册合格未消费的新确认集。

后续优先检验joint训练下的植物识别保持/参数更新稳定性，不继续冻结全部语言侧适配参数；
需另注册唯一单因素对照。不能把总体+0.035095当作已通过所有门槛，也不能因局部退化
断言整个MoE架构错误。新方案仍只能在开发集筛选，独立确认数据另行隔离/去重/标注注册。

## 关键文件

- 注册：`configs/development/agrimoe_connector_alignment_20261013_v2.json`。
- 训练入口：`scripts/tune_agrimoe_connector_alignment_v1.py`。
- 独立审计：`scripts/audit_agrimoe_connector_alignment_v1.py`。
- 原始结果与审计：`outputs/agrimoe_connector_alignment_20261013_v2/{result,completion_audit}.json`。
- 事后joint比较：同目录`exploratory_joint_vs_parent.json`，明确不改原晋级结论。
- Train身份分布：同目录`train_task_distribution.json`，0新增模型forward/更新。

正式三seed Test未重跑，正式权重/预测/冻结协议及Native400不覆盖；Native references不读取。
