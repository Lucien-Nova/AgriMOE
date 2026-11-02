# 均匀 SFT 续训的两个新增 seed 复核

PR #29 的 seed20261053 均匀续训在已消费 Development 上总体 primary 提高1.78个百分点，
Plant primary提高3.72个百分点，CDDM来源下降0.18个百分点、各CDDM任务退化未超过2个百分点。
任务加权组违反保护线，已拒绝。本轮唯一假设是相同均匀续训配方在另外两个seed上能重复Plant增益，
同时保持整体提升与CDDM逐任务保护。不运行加权组，不继续搜索损失、学习率或解码参数。

## 数据、起点和固定训练

仅使用原23999条Train，完整2283条calibration作为已消费Development；不使用Test/Native。
seed20261052从成功的GPU5重启candidate最终checkpoint开始，保留原GPU4失败；
seed20261054从原成功candidate最终checkpoint开始。每个起点的注册、seal、receipt、
独立CPU审计、checkpoint和Train-only语义表均按新注册中的SHA校验。

每个seed：固定seed shuffle全部Train，取前8192条，无放回；micro1、累积32、256次更新。
沿用PR #29的fresh AdamW、shared LR1e-5、residual LR1e-3、WD.01、betas(.9,.999)、
eps1e-8、clip1、BF16 eval-with-grad、答案CE+.1原Train语义辅助损失。
训练参数仍为bridge、LoRA和已有direct visual residual；基础模型和其余参数冻结。
只保存固定最终checkpoint，不按Development选择步数或加训。

每个seed在任何更新前先生成全部2283条min1 baseline；先写baseline_predictions与baseline_seal，
再恢复相同完整初始化并开始训练。seed20261054必须逐条精确复现PR #27的历史min1，
不一致即停止。seed20261052此前没有min1资产，本轮训练前生成是它首次冻结min1对照，
不会声称复现了不存在的历史min1。加载时仍检查原始初始化指纹、完整恢复和冻结模型不变性。

训练后生成同一2283条，固定greedy、min_new_tokens1、max_new_tokens96、batch1、原prompt和scorer。
推理使用原label-blind collator，答案、reference和语义目标不进入生成输入。

## 资源、预算和停止条件

2026-11-02用户同意双seed均匀复核并明确允许选择空卡，本轮选择GPU3和GPU4：

- seed20261052：GPU3 UUID `GPU-7908f748-7881-e0b3-8f8a-2072cefa1d75`。
- seed20261054：GPU4 UUID `GPU-a680361b-b871-e0f3-0e03-2e317749d1b6`。
- 每卡分配器上限20GiB，启动空闲至少24000MiB且无compute app；最多并发2。
- 每seed最多43200秒，整轮累计不超过86400 GPU秒；0自动重试。
- 总512 updates、16384曝光/backwards/teacher LM forwards、9132 generation requests、
  25516 Stage2 forwards、generation LM forwards最多876672。

沿用PR #29实际运行约3小时19分的估算，两个seed并行预计3–4小时，预检和共享机器负载会影响耗时。
预算上限是停止条件，不是承诺使用量；原始数据、答案、预测、权重只存本地ignored outputs。
任一worker失败/超时即终止仍运行peer并保存真实失败receipt，禁止覆盖、自动换卡或重试。
资产/源码漂移、基线重放差异、冻结参数变化、非有限值、未注册请求或预算超限同样停止。

## 审计、三seed汇总和预注册描述性检查

worker只测量并封存，不评分。launcher写真实exit/耗时receipt和双worker联合seal。
CPU auditor先检查全部seal/receipt，再重建Train流与答案/EOS/语义/视觉目标、优化器步数、
loss公式、可训练参数及冻结指纹，校验相同生成输入与完整预算，最后调用原scorer。
PR #29的seed53只读复用其已审计baseline/uniform指标，同时重新检查其seal/receipt与审计哈希；
不重复训练、不挑seed、不纳入weighted组。

所有三个seed各自对比自己的冻结baseline，报告所有指标与差值、三个seed的等权均值和样本标准差
（ddof=1），包含Plant primary、Plant short、CDDM来源和六个逐任务指标。
每seed描述性检查同时满足：总体macro dataset-task primary严格提升，Plant primary提高至少.02，
Plant short不下降，CDDM任一task primary退化不超过.02。
总体primary保持generation=Token F1、short=task-correct的原定义。
seed53用于提出配方，另外两seed是本次前瞻复核；三个seed都使用已消费Development，
不把汇总当独立确认、SOTA或自动晋级证据。即使通过也不自动重跑小Test、合并或启动DPO/GRPO。

## 文件和运行

- 新入口：`scripts/train_agrimoe_uniform_sft_replicates_v1.py`。
- 新注册：`configs/development/agrimoe_uniform_sft_replication_20261102_v1.json`。
- 新测试：`tests/test_uniform_sft_replicates_v1.py`。
- 控制计划：`../autoresearch/plans/agrimoe_uniform_sft_replication_20261102_v1.json`。
- 新工作区：`/home/remote/lichen/code/AgriMoE/.worktrees/uniform-sft-replication-20261102`。
- 输出：本工作区下`outputs/agrimoe_uniform_sft_replication_20261102_v1/seed20261052`与`seed20261054`。

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
 /home/remote/anaconda3/envs/GFM/bin/python -m scripts.train_agrimoe_uniform_sft_replicates_v1 \
 --mode preflight \
 --config configs/development/agrimoe_uniform_sft_replication_20261102_v1.json \
 --config-sha256 c8b4346fd9ef2c113ae9807e83da4d9b384ac8db55e7b9fcdf6b29b76f9a5e22 \
 --asset-root /home/remote/lichen/code/AgriMoE/AgriMoE
```

同入口支持validate/run/worker/audit。run需显式传两次`--authorize-gpu-uuid`，
验证已提交源码/控制计划和资源后才创建新输出。完成后以`CUDA_VISIBLE_DEVICES=''`执行audit。
本PR以未合并PR #29为依赖；不修改任何历史runner、协议、scorer或结果。

## 执行前验证

126项相关CPU测试通过（首轮125项、补充baseline封存拒绝测试后新增测试文件26项通过），
14条既有依赖warning；Ruff、py_compile、diff检查通过，完整CI未运行。
两个seed真实资产CPU预检均通过，Train23999/Development2283，未执行GPU forward。
source tree SHA256：`a0e613a97ee30e13b3ca841252dbf9758bf8463d4d76bc86a5948aea1ea34394`。
config SHA256：`c8b4346fd9ef2c113ae9807e83da4d9b384ac8db55e7b9fcdf6b29b76f9a5e22`。
控制计划SHA256：`b602c4b759d24d7b0020e6e7a050f1c6e8881cc4766eca86ba239ab5fea2b128`。
注册已按本轮用户授权启用；真实运行/审计结果在完成后另行记录，不预填有效分数。
