# 均匀 SFT 双seed复核 v2：空闲GPU0顺序运行

本文件是当前执行版本，依赖PR #29；PR #30先提交再启动。
原v1预检通过但GPU3/4在启动前被其他任务占用，v1未创建输出、未启动任何worker、0 GPU forward/更新。
保留v1注册和资源阻断摘要；不干预其他任务，不将v1写成训练失败或有效分数。

## 唯一资源修订

2026-11-02用户同意复核并授权选择空卡，当前使用GPU0 UUID
`GPU-cda6fe81-63da-c256-362d-226bd355b6e1`，先seed20261052、再seed20261054，单并发。
每个worker启动前重新检查无compute app、空闲至少24000MiB；每卡分配器上限20GiB。
每seed最多12小时、累计最多24GPU小时、零自动重试；若排队期间卡被占用则停止并留档。
预计两seed合计6–8小时。任何worker失败/超时阻断后续worker，禁止额外训练或自动换卡。

训练和评估合同与[v1协议](AGRIMOE_UNIFORM_SFT_REPLICATION_20261102_V1.md)完全相同：
每seed256更新/8192条原Train无放回曝光、均匀采样、同损失/参数/学习率、最终checkpoint；
训练前后各2283条已消费Development，min1/greedy/max96，原prompt/scorer。
seed54精确重放历史min1，seed52更新前封存首个min1对照。
两seed总512更新/16384曝光、9132生成、25516 Stage2 forwards，LM生成上限876672。
不读取Test/Native，不运行weighted或DPO/GRPO，不自动合并/晋级/进入小Test。

所有起点、Train语义目标、数据/生成/scorer绑定逐字段核对，与真实CPU预检通过的v1完全相同。
PR29 seed53的已有联合seal、两个worker receipt/seal和审计摘要重新核验通过。
执行后按原CPU auditor独立验证各seed目标、优化器、冻结范围和预算，再报告三个seed均值、
样本标准差、Plant增益与CDDM逐任务退化。已消费Development结果不能宣称独立确认或SOTA。

## 验证与冻结

相关测试累计覆盖133项：原125项、新增baseline测试，以及单卡成功/失败/超时/缺seal/
spawn异常/第二worker资源被占用等新增路径。最新新入口33项通过；14条既有依赖warning。
Ruff、语法检查、diff检查通过；完整CI未宣称通过。

注册SHA256：`6175bb598f04d9efd060dfebb83c0a469d5682a344c818fbdb2a29277127a498`。
源码tree SHA256：`958fef62819e0f145ce04164b1208c4214880c41ae8e84503ca844ac165945b7`。
控制计划SHA256：`9696bad71e258d7fc22cc1fb9de4841ad3a6c8323431425640fa24b057c44f1c`。

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /home/remote/anaconda3/envs/GFM/bin/python -u -m scripts.train_agrimoe_uniform_sft_replicates_v1 --mode run --config configs/development/agrimoe_uniform_sft_replication_20261102_v2.json --config-sha256 6175bb598f04d9efd060dfebb83c0a469d5682a344c818fbdb2a29277127a498 --asset-root /home/remote/lichen/code/AgriMoE/AgriMoE --authorize-gpu-uuid GPU-cda6fe81-63da-c256-362d-226bd355b6e1
```

完成后的CPU审计命令：

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /home/remote/anaconda3/envs/GFM/bin/python -u -m scripts.train_agrimoe_uniform_sft_replicates_v1 --mode audit --config configs/development/agrimoe_uniform_sft_replication_20261102_v2.json --config-sha256 6175bb598f04d9efd060dfebb83c0a469d5682a344c818fbdb2a29277127a498 --asset-root /home/remote/lichen/code/AgriMoE/AgriMoE
```

输出：新工作区的`outputs/agrimoe_uniform_sft_replication_20261102_v2`，每seed子目录单独保留。
本地后台监督进程先执行固定run，再在成功后执行CPU audit；不追加训练或外部调用。
