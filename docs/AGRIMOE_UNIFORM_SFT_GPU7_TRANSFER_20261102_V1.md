# seed54迁移GPU7，保留GPU0上正在运行的seed52

2026-11-02用户明确指定seed20261054放GPU7；本轮只重新绑定尚未启动的seed54。
GPU7 UUID `GPU-1de8deba-8f38-86a3-1300-f9fbf0d5527b`，存在858MiB常驻任务；不干预其他进程，
按用户指定共享，分配器上限20GiB、启动空闲至少24000MiB。seed52继续使用GPU0，不重启。
两个seed训练和评估合同、原始Train/Development、损失、min1、scorer与检查门槛均不变。
各256更新/8192 Train曝光，累计512更新/16384曝光；各自baseline/final共9132生成。
最多12小时/seed（seed52已运行时间计入），累计24GPU小时，零重试，无Test/Native/下一阶段。

## 调度转移与真实receipt

旧串行launcher及其CPU supervisor暂停，seed52独立worker不暂停。
在隔离worktree中新增转移控制器和注册，避免修改seed52在用的源码、config与输出。
旧seed54子目录必须不存在。GPU7只启动seed54；新controller同时监督既有seed52。
seed52结束后，暂停的原父进程保留其zombie实际wait status；新controller核对PID/start ticks、
记录真实exit code和seal，再终止仅有调度作用的旧CPU进程，彻底取消旧GPU0队列。
不把旧双seed GPU0 campaign伪装成成功，不额外重复训练。

GPU7退出由Popen记录。新receipt分别绑定每个worker自己的原始注册/source/GPU与seal。
CPU auditor先校验两边seal/退出证据，再按原算法重算目标、优化器、冻结范围、生成输入和预算。
同样复用审计通过的seed53并汇总三个seed；失败留档、不重试、不自动晋级或小Test。
单侧失败保留另一侧已授权工作，不因新GPU7初始化问题丢失既有seed52训练。

## 修改与验证

原worker仅增加显式的validated_output_root参数供已验证的新入口复用，科学实现不变；
只有新隔离工作区包含此改动。新入口和原入口CPU回归覆盖80项；其中转移测试14项，
包括真实CPU子进程0/非零/信号退出、PID解析、只启动GPU7、保留继承worker、失败/缺seal拒绝、
注册逐字节复制（避免JSON格式变化引入哈希漂移）。真实seed54资产CPU预检通过。
Ruff/py_compile通过；启动前未预填真实GPU性能结果，完整CI未核验。

源码SHA256：`5fd17b8483e2421e9a814509182148b90ac8cdcc400c241ba4dc0e750f66eb5c`。
注册SHA256：`dc8dd481ca53fd8022b249611804bc692da064c131644bd73fdd2f2a5a56eb40`。
控制计划SHA256：`f16a387308c4b3185c06773ff9ca97d930d4b78bc05ae76bf3ca41e1c3dff0ec`。

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /home/remote/anaconda3/envs/GFM/bin/python -u -m scripts.transfer_agrimoe_uniform_sft_gpu7_v1 --mode run --config configs/development/agrimoe_uniform_sft_gpu7_transfer_20261102_v1.json --config-sha256 dc8dd481ca53fd8022b249611804bc692da064c131644bd73fdd2f2a5a56eb40 --asset-root /home/remote/lichen/code/AgriMoE/AgriMoE
```

运行目录：`/home/remote/lichen/code/AgriMoE/.worktrees/uniform-sft-gpu7-transfer-20261102`。
新输出：`outputs/agrimoe_uniform_sft_gpu7_transfer_20261102_v1`。
旧seed52证据仍留在原v2输出，转移后的receipt/三seed汇总在新输出。

## 完成结果：拒绝此续训配方

两个worker均实际退出0，各完成256更新、8192 Train曝光和baseline/final各2283条生成。
seed52耗时3小时23分21秒，seed54耗时3小时27分56秒，累计worker耗时6.85小时，
含生成、训练与封存，不等于GPU内核活跃时长。CPU审计于北京时间2026-11-02 20:01完成，
状态为`CPU_AUDIT_PASS`。原GPU0待运行seed54队列已取消，没有重复训练。

下表为Development上的总体主指标，即12个dataset-task主分数的宏平均。
generation任务用Token F1，short任务用task_correct；这些值不是全量Test成绩。

| Seed | 续训前 | 均匀续训后 | 变化（百分点） |
| --- | ---: | ---: | ---: |
| 20261052 | 57.28% | 55.38% | -1.91 |
| 20261053（PR #29复用） | 56.17% | 57.95% | +1.78 |
| 20261054 | 57.53% | 55.79% | -1.75 |
| 三seed均值 ± 样本标准差 | 57.00% ± 0.72 | 56.37% ± 1.38 | -0.63 |

其他三seed均值如下；dataset指标按样本聚合，变化单位为百分点。

| 指标 | 续训前 | 均匀续训后 | 变化 |
| --- | ---: | ---: | ---: |
| 总体micro主指标 | 56.64% | 56.03% | -0.62 |
| CDDM Token F1 | 70.34% | 69.47% | -0.87 |
| PlantExpertVQA主指标 | 43.32% | 42.94% | -0.37 |
| Plant短答案正确率 | 59.60% | 57.16% | -2.44 |

seed52和seed54均未通过四项预注册检查：总体提升、Plant提升至少2个百分点、
Plant短答案不下降、CDDM每个任务退化不超过2个百分点。
其中seed52的CDDM任务1/2分别下降2.02/4.45个百分点，seed54的任务2下降2.58个百分点。
Plant任务1的三seed平均下降6.25个百分点，是短答案退化的重要来源；
这只是定位表现变化，不证明具体训练机制或唯一根因。

因此不晋级、不合并此效果方案，保留续训前模型以及全部负结果。
seed53曾用于选择配方，三seed均值仅作描述；已消费Development和CPU证据审计
不等于独立确认或完整GPU重放，不作显著性/SOTA声明。没有追加训练、Test或自动下一阶段。

Git精选结果：`experiment_results/agrimoe_uniform_sft_gpu7_transfer_20261102_v1_result.json`。
其中保留全部seed主指标、逐任务变化、样本标准差、预算、权重和证据哈希。
本次归档重新核验joint seal、两个新worker及PR #29的58个seal条目，
并独立重算汇总和检查结果；原始预测、references与权重仅留本地，不纳入提交。
