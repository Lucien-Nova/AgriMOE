# v6-1：GPU0 corrected target-contract 注册

用户本轮明确启动 8 次新实验，指定 GPU0、严格禁止 Test/Native，并选择已修正的
target-contract 为首个实验。Campaign ID 按用户指定保持 `research_campaign_20261024_v6`；
这是新注册，不重开旧账本，不修改旧源码或封存资产。

首个实验只验证训练合同：原 64 Train 单遍、16 已消费且 parent 可能见过的
Train-derived probe，控制仅训练 bridge，候选训练 bridge+已有 LoRA。两臂恢复同一 parent，
各 fresh AdamW、16 updates、64 exposures、LR1e-5、accum4、固定最终 step16。
参数量和反向成本不同，不声称 FLOPs 匹配。原答案仅作训练监督，生成输入清除答案概念。

固定总计 32 updates、128 backward、128 teacher LM、240 Stage2、112 generation requests，
greedy max96/min2、batch1。生成先 seal 后评分；成绩只作描述。合同门槛为 targets、
持续 optimizer steps、冻结状态、预算、leases、seal 和独立 CPU 重算全部通过。
即使审计通过，也不晋级模型、不声称新的性能收益、独立确认或 SOTA。

资源沿用现有保守上限：新 campaign 最多 8 次×7200s、总计57600s（16h）预约；
单并发，GPU0 UUID `GPU-cda6fe81-63da-c256-362d-226bd355b6e1`，共享，
分配器20GiB、启动空闲至少24000MiB。加载、两臂和评估均计时，失败记完整预约，不退款、
不自动重试或加次数。八个 FD/inode locks 排斥旧 campaign worker；不干预其他进程。
第1次完成后关闭执行等待后续新注册，剩余7次不隐式执行。

本轮使用 `/home/remote/anaconda3/envs/GFM/bin/python`。基础环境的 `scripts` 名称冲突和
缺少 rasterio 是先前预检环境问题；未安装任何依赖。先前旧测试在正确环境5/5通过，
新旧相关测试16/16通过。新版本仅更换 campaign/注册/入口绑定及锁，不改变训练算法。

项目根命令：

```bash
CUDA_VISIBLE_DEVICES='' PYTHONPATH=. /home/remote/anaconda3/envs/GFM/bin/python -m pytest -q tests/test_target_contract_20261024_v6.py tests/test_target_contract_20261022_v1.py
CUDA_VISIBLE_DEVICES='' /home/remote/anaconda3/envs/GFM/bin/python -m scripts.train_agrimoe_target_contract_v2 --mode validate --config configs/development/agrimoe_target_contract_20261024_v6_1.json
```

正式 run/audit 命令以及 SHA 绑定见 `../autoresearch/plans/target_contract_20261024_v6_1.json`。
首次模型执行前提交两仓库源码/注册，launcher 记录两 commit、源码/注册/计划/campaign/预约 SHA。
仅保存聚合结果和审计摘要到 Git，预测、references、逐步报告和小权重留在本地忽略目录。

## 最终关闭

v6-1 的 worker 已封存全部测量，但 launcher 在写 completion receipt 前被会话中断，按失败保留并计费；没有伪造成功 receipt，也没有重跑原 ID。用户随后明确要求用完八次，因此 v6-2 至 v6-8 以独立 ID 重新注册，全部完成并通过 CPU_AUDIT_PASS。

汇总：`experiment_results/research_campaign_20261024_v6_summary.json`。campaign 已关闭，执行开关为 false；没有后台 worker、没有 Test/Native 访问，也没有晋级或 SOTA 声明。
