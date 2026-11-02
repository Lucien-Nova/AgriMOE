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
Ruff/py_compile通过；完整CI和真实GPU性能结果未预填。

源码SHA256：`5fd17b8483e2421e9a814509182148b90ac8cdcc400c241ba4dc0e750f66eb5c`。
注册SHA256：`dc8dd481ca53fd8022b249611804bc692da064c131644bd73fdd2f2a5a56eb40`。
控制计划SHA256：`f16a387308c4b3185c06773ff9ca97d930d4b78bc05ae76bf3ca41e1c3dff0ec`。

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /home/remote/anaconda3/envs/GFM/bin/python -u -m scripts.transfer_agrimoe_uniform_sft_gpu7_v1 --mode run --config configs/development/agrimoe_uniform_sft_gpu7_transfer_20261102_v1.json --config-sha256 dc8dd481ca53fd8022b249611804bc692da064c131644bd73fdd2f2a5a56eb40 --asset-root /home/remote/lichen/code/AgriMoE/AgriMoE
```

运行目录：`/home/remote/lichen/code/AgriMoE/.worktrees/uniform-sft-gpu7-transfer-20261102`。
新输出：`outputs/agrimoe_uniform_sft_gpu7_transfer_20261102_v1`。
旧seed52证据仍留在原v2输出，转移后的receipt/三seed汇总在新输出。
