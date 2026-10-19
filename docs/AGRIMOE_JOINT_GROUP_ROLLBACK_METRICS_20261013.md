# AgriMoE joint 参数组回滚开发诊断

日期：2026-10-13。状态：四臂完成、退出0、独立CPU审计PASS；探索性开发诊断，非独立确认，未晋级。

## 实验合同

- 注册：`configs/development/agrimoe_joint_group_rollback_20261013_v1.json`。
- 基座完整恢复正式epoch1 parent，再覆盖regularizer-fixed parent；使用同一joint最终64-update checkpoint。
- 精确训练注册分组：bridge 91、LoRA 144、MoE 408张量，无重叠、覆盖643 key。回滚仅替换目标组至fixed parent；每臂重新构建模型，非目标完整state fingerprint和生成前后完整state fingerprint一致。
- 四臂各256条已反复消费Development，同提示/视觉/greedy96、min2、micro2、eval capacity2.0。生成答案用sentinel替换，评分使用原开发答案。
- **1024条生成，0 backward/optimizer updates，0 Train exposures**；GPU1完整UUID绑定，启动前无compute apps、free至少30000MiB。
- joint replay 256/256逐条精确复现旧输出；四臂共同prediction seal后评分；报告全部臂，不按分数选checkpoint或提前评分。
- 回滚是训练后条件性消融，不等价于冻结该组重新训练。CI为重复使用Development上的探索性条件证据，未做多重比较校正；不保证泛化。

## 完整指标

宏F1为macro dataset-task，不能与外部188743条Test macro-task横比。植物识别为43条样本加权F1（CDDM22/PlantExpertVQA21），不取两数据集简单均值。

| 模型 | 宏F1 | Micro F1 | Micro EM | 植物识别F1 |
|---|---:|---:|---:|---:|
| fixed parent | 0.412925 | 0.417435 | 0.140625 | 0.637209 |
| joint（精确复现） | 0.448020 | 0.453263 | 0.187500 | 0.572536 |
| 回滚连接器 | 0.451906 | 0.456793 | 0.148438 | 0.588815 |
| 回滚LoRA | 0.413205 | 0.417706 | 0.136719 | 0.615172 |
| 回滚MoE | 0.418105 | 0.422570 | 0.144531 | 0.638427 |

| 模型 | 相对joint宏F1增益 | 95%配对CI | 相对parent宏F1增益 | 95%配对CI | 最差task category相对parent |
|---|---:|---|---:|---|---:|
| joint（精确复现） | +0.000000 | [+0.000000, +0.000000] | +0.035095 | [+0.011014, +0.058418] | -0.064673 |
| 回滚连接器 | +0.003885 | [-0.010808, +0.017448] | +0.038981 | [+0.012455, +0.064502] | -0.048394 |
| 回滚LoRA | -0.034816 | [-0.058976, -0.008948] | +0.000280 | [-0.013183, +0.013991] | -0.032324 |
| 回滚MoE | -0.029916 | [-0.050155, -0.009074] | +0.005180 | [-0.012849, +0.022992] | -0.041186 |

Bootstrap：按dataset-task分层配对重采样2000次，seed20261013，复用统一开发scorer。

## 逐任务变化

以下全部相对fixed parent；task category按该task所有样本加权。

| 模型 | 描述task0 | 植物识别task1 | 健康task2 | 疾病task3 | 症状task4 | 推理task5 |
|---|---:|---:|---:|---:|---:|---:|
| joint（精确复现） | +0.035197 | -0.064673 | +0.171829 | +0.063769 | -0.008457 | +0.015808 |
| 回滚连接器 | +0.043313 | -0.048394 | +0.174114 | +0.029307 | +0.034624 | +0.002212 |
| 回滚LoRA | -0.032324 | -0.022038 | +0.033014 | +0.021278 | -0.006045 | +0.007773 |
| 回滚MoE | -0.025203 | +0.001218 | +0.065372 | +0.035642 | -0.041186 | -0.006375 |

## 结论与下一步

1. 回滚MoE使植物识别相对joint增加0.065891，回到parent附近，但整体宏F1下降0.029916，CI不含0。这支持存在任务收益/保持权衡，而非证明MoE整体无用。
2. 回滚LoRA使植物识别相对joint增加0.042636，但整体宏F1下降0.034816，CI不含0；语言侧更新同样有收益与退化。
3. 回滚连接器相对joint宏F1增加0.003885，CI跨零；Micro EM从0.187500下降至0.148438，不能只根据最高F1称它更优。
4. 所有臂相对parent均有task category下降超过0.02，没有可自动晋级候选。原connector-only失败门槛与原四阶段状态不改变。
5. 下一项拟注册**MoE组LR降至原来的1/4（2.5e-5）**单因素训练对照，bridge/LoRA仍1e-4，其余初始化、数据流、64updates/512曝光、loss/解码不变。该倍率是待检验的工程选择，不是本次消融证明的最优值；本轮没有启动这一训练，不扫多个倍率后只报最好。
6. 后续若执行，候选相对新joint control和fixed parent均须macro增益至少0.02、CI下界>0、所有task category退化不超过0.02、micro F1不降；首次forward前另注册，失败保留。门槛通过才能扩大/三seed；独立确认还需合格未消费新数据。
7. **SOTA仍未达到**；不重跑旧正式Test，不读Native references，不覆盖旧预测/权重/证据。

## 审计与产物

- 独立CPU审计：870项注册输入hash、56项旧证据hash、9项保护资产，8项配对comparison/CI独立复算。
- 新旧小checkpoint逐组fingerprint核验；完整模型非目标状态和生成前后状态一致是运行时记录，CPU审计核验记录一致性，未重新加载完整基座独立replay。
- 联合CPU回归63 passed；审计脚本语法检查及比较/拒绝smoke PASS；工程warning仅pkg_resources弃用提醒。
- 输出：`outputs/agrimoe_joint_group_rollback_20261013_v1/`，含registration/prepare、四臂predictions与rollback_audit、prediction_seal、scored、result、exit_code、completion_audit、独立audit_recompute.py。
- GPU运行已退出，当前无本轮后台训练或推理；其他用户进程未干预。
