# AgriMoE 正则生命周期修复：开发对照

日期：2026-10-13。最终状态：COMPLETE，AUDIT_PASS，CONTINUE_GATE_FAIL，NO_PROMOTION_NO_TEST。

## 问题与最小变更

既有 bridge 在 route 上下文退出后读取 MoE auxiliary loss；上下文清理使
Revision2SemanticSparseMoE 返回零。此前已用 CPU 探针复现，诊断审计通过。
新实现必须在上下文有效期间获取正则，保留计算图和 task-MI 所需上下文，
并保持上下文异常清理、生成路径和 state_dict 兼容。封存实现不修改。
修复一个确定的软件缺陷不代表必然改善生成指标。

## 事前预算与决策

- original / fixed 两臂，共同正式 seed20260911 epoch1 parent；它已 MoE-aligned，非冷启动。
- 重用既有干净 Train selection_pack：CDDM、PlantExpertVQA 各16条，共32条。
- 每臂64 updates，microbatch2 × accumulation4，effective batch8；512曝光。
- 三组LR均1e-4；fresh AdamW(.9,.999)、eps1e-8、WD.01；BF16、clip1。
- router noise0，Stage2 auxiliary weight0；不增加基础decoder解冻。
- 重用已消费256 Calibration 开发 cohort；不是新的独立确认。
- 两臂相同训练顺序、seed20261013、left-padding生成修复、formal提示与解码预算。
- 推理屏蔽答案衍生concept语义，只保留task条件；每臂同样处理。
- 此轮固定greedy max_new_tokens96/min_new_tokens2、microbatch2；仅评估capacity2。
  不冒称复用了历史mode-specific解码预算，不与历史canonical分数作同条件因果横比。
- 两臂预测先落盘并seal，再计算评分和配对bootstrap；不读取Native references。
- 主指标：Calibration macro dataset-task answer Token F1。
- 继续门槛：fixed-original >= .01，paired bootstrap95%CI下界 > 0，
  每任务Token F1差值 >= -.02，Train micro Token F1差值 >= -.02。
- bootstrap2000次，seed20261013；不通过不追加本配方训练。
- 即使通过也只授权建议下一轮独立注册验证，不替换正式模型、不访问正式Test。

## 安全与审计

运行前绑定完整GPU UUID，要求没有计算进程且空闲显存至少30000MiB。
低利用率不代表空闲；不终止或signal其他用户进程。
注册须绑定输入、代码、Qwen文件哈希和ordered identities，并在首次forward前封存。
新目录有防重复启动锁；失败保留，不自动重训。
九项受保护正式/Native资产已在准备阶段逐字节SHA核验一致。

两臂完成且退出0；两臂预测先联合seal再评分，独立完成审计通过。完整结果如下。

## 注册与运行入口

注册：`configs/development/agrimoe_regularizer_lifecycle_20261013_v1.json`。
字节SHA256：`3032ce1f65983fb71b42b09f3a8c5c2970c67810ed509ec2dd29ea6fbc5f70e1`。
prepare绑定的canonical JSON SHA256：
`328b59ccb28b26896d454e70e02520e7e226397cab0d27d1bdc9837bb4093401`。
20项实现/测试依赖与9个Qwen文件的SHA均在首次forward前核验通过。

输出：`outputs/agrimoe_regularizer_lifecycle_20261013_v1/`。
GPU0 UUID：`GPU-cda6fe81-63da-c256-362d-226bd355b6e1`；逻辑device为cuda:0。
目标空闲显存最低30000MiB，torch per-process memory fraction .70。

第一遍后台shell PID4121107未存活到Python入口；日志0字节，无run_started锁、
GPU forward或训练曝光。保留`launch_interruption.json`，不计为训练重跑。
第二遍工具托管会话1162、shell PID4138482，入口日志为`run_managed.log`。
实际Python PID和完成状态以`pipeline_status.json`与`exit_code.txt`为准。

本轮两臂合计1024次Train曝光（并非1024条独立训练数据）；32条每臂各出现16次。
最后需要运行无forward审计：

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
/home/remote/anaconda3/envs/GFM/bin/python -m scripts.audit_agrimoe_regularizer_lifecycle_v1 \
  --config configs/development/agrimoe_regularizer_lifecycle_20261013_v1.json
```

## 运行前正确性复核

最小修复、Revision2 MoE及runner相关首次联合测试：25 passed（14条依赖弃用警告）。
新增独立预算/trace审计后联合回归33 passed，JUnit记录于输出目录`verification_tests.xml`。
修复测试包含真实CPU tiny Qwen/MoE forward、有限非零正则、router梯度、task MI、
异常清理/重试、连续forward、generate隔离和state_dict严格兼容。
runner测试核验旧单样本ID哈希列表与当前ordered-ID摘要不可混比、固定32条
不必等于旧4096条序列，以及其他GPU有进程不应被误判为目标卡占用。
以上均在首次GPU forward前完成；发现并修复的入口预检缺陷没有消耗训练曝光。

## 最终结果

| 指标 | original | fixed | fixed-original |
|---|---:|---:|---:|
| Calibration macro dataset-task Token F1 | 0.4031930249552033 | 0.4129248993643026 | +0.009731874409099311 |
| Train micro Token F1 | 0.5027082738782911 | 0.5342005945564023 | +0.03149232067811125 |
| Train sample-balanced teacher-forced loss | 0.7742599134217016 | 0.6386110996973002 | -0.1356488137244014 |

主指标paired bootstrap95%CI：[-0.005659633367970749, 0.023563364659736994]。
task-category3差值-0.03601072756440963，低于允许的-.02。
因此三条条件未通过：gain不足.01，CI下界不大于0，最差任务退化超限。
**不因四舍五入接近.01而放宽门槛，不追加本配方训练，不晋级或替换正式模型。**

每臂64 updates / 512曝光，两臂首更新语言loss完全一致（1.4415324032306671）。
original64步正则全0；fixed正则范围[0.01153956400230527, 0.012694476172327995]。
两臂均64/64步触发clip；不能把这次修复说成解决了梯度裁剪问题。
独立审计复核实际逐更新样本trace、fresh optimizer、共同parent/seed/参数集合、
四份预测/权重/trace的seal、逐样本F1、配对bootstrap、评分晚于joint seal、9项保护资产。
审计新增model forward为0；TF loss和梯度量属于运行时记录，不声称重新forward核验。

结果与证据：
- `outputs/agrimoe_regularizer_lifecycle_20261013_v1/result.json`
- `outputs/agrimoe_regularizer_lifecycle_20261013_v1/prediction_seal.json`
- `outputs/agrimoe_regularizer_lifecycle_20261013_v1/completion_audit.json`
- `outputs/agrimoe_regularizer_lifecycle_20261013_v1/paper_evidence_manifest.json`
- `outputs/agrimoe_regularizer_lifecycle_20261013_v1/completion_verification.log`
- `outputs/agrimoe_regularizer_lifecycle_20261013_v1/verification_tests.xml`

## 解释与后续方向

确定的软件缺陷已经修复，真实3B链路中的正则恢复非零，并改善这轮Train拟合；
但该单seed、短预算、已消费开发集对照没有证明稳定泛化收益。
这是开发修复/消融证据，不是独立确认、正式Test或SOTA成绩。
本轮fixed checkpoint不能称为最终模型，正式三seed结果不替换。

下一优化重点转向视觉桥接有效性，而非扩大数据、再调warmup或盲目加MoE模块：
先做无需新训练的视觉token/Query-Former/decoder前缀数值与梯度链路检查，
检查正确视觉为何没有稳定超过零视觉，并分任务查看答案模式/生成契约。
只有定位具体缺陷后，才单独注册最小修复及等预算对照；本轮没有启动下一轮训练。
已有103和256开发cohort均已消费，不冒充新的独立确认，不用正式Test筛选修复。

论文可写的条件性结论：恢复非零MoE正则改善了小样本Train拟合，但开发收益置信区间
跨零且存在任务退化，按预设门槛不晋级；不能宣称正则修复显著提升泛化或超过外部SOTA。
