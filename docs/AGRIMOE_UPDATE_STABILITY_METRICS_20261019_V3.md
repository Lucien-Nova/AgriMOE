# 单步更新稳定性 v3：实测与独立 CPU 审计

状态：GPU worker exit 0，CPU_AUDIT_PASS，诊断效果门槛通过。仅四条已消费 Train，非泛化/SOTA结果。
源代码版本 `f82e166`；控制版本 `0e6a41a`。详细资产/配置/计划指纹见
`experiment_results/update_stability_20261019_v3_summary.json`。

## 同 parent、fresh AdamW 的一步对照

|配方|更新前 crop CE|更新后|delta，越低越好|
|---|---:|---:|---:|
|control LR1e-4|4.075058|4.954699|+0.879641|
|candidate LR1e-5|4.075058|3.638660|-0.436398|

candidate 相对 control 的 delta 优势1.316039，大于预注册容差0.000050751。
这支持当前固定起点的**一步步长敏感性**，不证明历史32步退化的唯一根因。

|来源|共同起点|control后|candidate后|
|---|---:|---:|---:|
|CDDM|3.857344|4.267716|3.718977|
|PlantExpert|4.292772|5.641682|3.558343|

两来源candidate均改善，满足非退化保护。两个臂初始梯度范数同为102.611580，
clip后约1；参数实际更新L2分别0.106453与0.010645。22个可训练tensor没有梯度，
运行时记录名单并确认未更新；不把当前输入下的未使用任务/辅助分支自动判为bug。

## 视觉利用仍未证实

|条件|共同起点CE|control后|candidate后|
|---|---:|---:|---:|
|正确图|4.075058|4.954699|3.638660|
|零视觉|3.832773|7.058523|3.587707|
|错图|3.882832|5.171255|3.682287|

candidate正确图优于错图，但仍不如零视觉；不能据四条Train的teacher-forced loss
声称学会识别、视觉因果利用或开放生成提升。没有八候选/自由生成EM/F1结果。

## 完整预算与审计边界

实际2 updates、4 backwards；训练Stage2 8 / LM16，评估Stage2 56 / LM112；自由生成0。
总Stage2 64 / teacher-forced LM128，与注册完全一致；无重试、追加训练或选最好checkpoint。
文件mtime估计worker墙钟318.911秒，非独立GPU计费测量。

两臂测量与small checkpoint先联合seal后汇总。CPU独立复算seal、loss、small checkpoint
全部key/dtype/shape/finite、非活跃small tensor不变、实际更新量和初始active指纹。
完整基座未另存，其不变性为运行时指纹证据；审计未重放GPU、未独立重载完整基座。
54项相关CPU测试通过；未访问封存Test/Native标签、未替换正式模型。

## PR决定

[PR #1](https://github.com/Lucien-Nova/AgriMOE/pull/1) 的诊断效果门槛已通过，
但远程mergeable_state为unstable，CI检查和状态详情HTTP403，尚不能确认CI通过。
因此保持Draft/unmerged，不因为局部正结果绕过CI。`promote=false`、`claim_sota=false`。

下一项研究应另注册多步稳定性及视觉依赖验证，不直接扩大到全量训练。
本轮未启动后续实验，也未将LR1e-5应用到正式模型。
