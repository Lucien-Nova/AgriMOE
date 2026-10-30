# 匹配预算的任务加权 SFT 续训（GPU5/GPU6获批并行）

本轮依据已有Train/Development诊断：Plant来源并非低采样（12000/23999），
min1已修复相当部分短答案结束问题，但物种、疾病识别与推理任务仍有较多错误。
原训练已经包含答案EOS监督。本轮不改答案、EOS目标、模型结构、损失或解码合同，
只比较均匀Train采样与固定任务加权采样；不使用Test标签/错题来选样或设计训练目标。

## 固定对照

两组从seed20261053的同一个已完成candidate最终checkpoint开始。
均匀续训组并非原bridge+LoRA control：本轮两组都训练bridge、LoRA、direct visual residual，
基础LLM、缓存视觉编码器及其余参数冻结。
均fresh AdamW，shared LR1e-5、residual LR1e-3、WD.01、betas(.9,.999)、eps1e-8、clip1。
LR和CE+.1固定Train-only语义辅助项沿用旧训练入口，两组完全相同。
使用eval-with-grad/bf16、micro1、累积32，每组256更新/8192曝光，固定最终checkpoint。
本轮没有同时搜索LR或新增语义类；不声称参数/FLOPs完全匹配，因为答案长度分布不同。

| 项目 | 均匀续训 | 加权续训 |
|---|---|---|
| 起点、可训练参数、优化器、损失、更新数 | 相同 | 相同 |
| 采样 | 对23999条Train固定seed shuffle，取前8192条 | 每批8条CDDM+24条Plant |
| Plant每批六任务名额 | 由原Train比例决定 | 2、6、2、6、2、6 |
| Plant重点任务 | 原比例 | 物种识别、疾病识别、推理 |
| 原答案及长答案 | 保留 | 保留 |
| 每组内部重复采样 | 无 | 无 |

真实CPU预检分配：均匀组CDDM4121/Plant4071；加权组CDDM2048/Plant6144，
Plant task1/3/5各1536条、task0/2/4各512条。采样只依据Train来源、task_id与固定seed；
不依据答案长短、Dev正确率或Test预测挑选行。两个组不必包含相同样本，采样分布即唯一因素。

## 运行和审计顺序

1. 检查Train23999/Development2283边界、原checkpoint/receipt/seal、Train语义表与原min1审计资产。
2. GPU执行前冻结提交、源码/config/控制计划SHA和具体资源；新建独立输出。
3. 每张GPU使用当前冻结checkpoint在原2283条Development上独立完整重放min1。
   **必须与历史min1逐条字符串一致才开始训练**；漂移停止，禁止借此解释成训练收益。
4. 两组分别恢复相同完整初始化指纹、相同小参数库，清空梯度，fresh优化器，执行固定Train流。
5. 每组最终checkpoint使用同样min1/greedy/max96、batch1评估完整2283条Development。
6. 保存连续optimizer状态、实际token/EOS/语义/visual目标与loss receipts、请求trace、冻结指纹。
   联合measurement seal后worker退出，launcher写真实完成receipt，CPU auditor通过后才评分。
7. CPU audit重建两个Train流、目标和计数，检查相同初始化、同参数组/超参、实际更新及冻结范围；
   输出baseline、uniform、weighted完整来源/任务指标，保留全部负结果。

| 整轮预算 | 数量 |
|---|---:|
| optimizer updates | 512 |
| Train曝光/backward/teacher LM forward | 16384 |
| generation requests（两卡各baseline+各自训练后） | 9132 |
| Stage2 forwards | 25516 |
| generation LM forwards上限 | 876672 |
| 自动重试/自动下一阶段 | 0 |

## 固定描述性检查

weighted同时对baseline和uniform检查：Plant来源primary至少提高.02，
整体macro dataset-task primary不下降，Plant short task-correct不下降，
CDDM任一任务primary下降不超过.02。
主指标沿用原Development scorer：generation为token F1、short为task-correct。
这些是已消费Development上一个seed的研究筛选，不是SOTA或独立确认门槛；
通过也不自动合并、扩seed、评测Test、SFT追训或DPO/GRPO。

## 执行状态与验证

2026-10-30用户明确批准GPU5和GPU6：均匀组绑定GPU5 UUID
`GPU-6277c062-34f6-99c8-c94b-728ea2a63b82`，加权组绑定GPU6 UUID
`GPU-fea86bbe-0cbb-b012-7030-805976d5eb9a`。
`execution_enabled=true`、`approved_by_user=true`，每卡20GiB、启动空闲至少24000MiB。
每组最多12小时，并发2，总GPU墙钟预算仍不超过24小时，零自动重试。
每张卡完整重放一次基线，总生成量比串行草案增加2283条；训练512更新/16384曝光不变。

两个worker各自新建子目录uniform/weighted、保存初始化指纹与原始产物；
launcher记录每组实际退出与耗时，一组失败/超时即停止另一组，失败全部留档。
两个子seal与receipt齐备后再联合封存，由CPU auditor检查跨GPU初始化一致、
各自精确重放、Train目标/优化器与总预算，然后汇总三种模型状态的指标。

119项相关CPU测试通过，14条既有warning；新增分卡/并发/聚合预算与真实launcher
拒绝路径测试（CPU mock子进程，无GPU forward），其余包含实际CPU AdamW检查。
真实资产预检通过，Ruff和py_compile通过。完整CI不宣称通过；
真实GPU启动状态及训练结果须按实际运行另行报告。

运行工作区：`/home/remote/lichen/code/AgriMoE/.worktrees/task-weighted-sft-20261030-v1`。
原项目只读资产root：`/home/remote/lichen/code/AgriMoE/AgriMoE`。
新模块：`scripts.train_agrimoe_task_weighted_sft_v1`，支持validate/preflight/run/worker/audit。
注册：`configs/development/agrimoe_task_weighted_sft_20261030_v1.json`。

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /home/remote/anaconda3/envs/GFM/bin/python -m scripts.train_agrimoe_task_weighted_sft_v1 \
  --mode preflight --config configs/development/agrimoe_task_weighted_sft_20261030_v1.json \
  --config-sha256 e04eb792424ea24fe4ed8e9e512c052b9c65a757b5ed38693f3f970bdd87c607 \
  --asset-root /home/remote/lichen/code/AgriMoE/AgriMoE
```

原始答案、逐样本预测、权重和receipts只存本地ignored outputs；Git保存源码、注册与经审查汇总。


## 运行结果（2026-10-30）

两个worker均成功完成256更新/8192曝光与完整Development最终生成。
均匀组耗时11944.35秒（3小时19分），加权组11732.06秒（3小时16分）；
约于17:33/17:30（Asia/Shanghai）完成。累计GPU墙钟23676.41秒（6.58GPU小时），
低于24GPU小时上限；两组及联合seal、实际exit0 receipts、CPU audit均通过。
实际512 updates/16384 backwards、9132 generation requests、217223 generation LM forwards、
25516 Stage2 forwards，均在注册预算内；收尾时已复核当前artifact/receipt哈希一致。

以下全部是固定seed20261053、同一2283条已消费Development、同一min1/scorer的结果，
不能混入此前两种子平均或Test pilot成绩。总体/Plant来源primary仍为generation F1与short
正确率按原scorer的汇总；CDDM全为generation，因此来源primary即micro token F1。

| 指标 | 初始candidate | 均匀续训 | 加权续训 |
|---|---:|---:|---:|
| 总体macro dataset-task primary |56.17%|**57.95%**|57.32%|
| CDDM来源token F1 |70.41%|70.23%|68.63%|
| Plant来源primary |41.62%|45.33%|**45.68%**|
| Plant short task-correct |55.50%|62.83%|**63.09%**|

均匀组相对起点：总体+1.78个百分点、Plant primary+3.72、short+7.33；
CDDM来源-0.18个百分点，任一CDDM任务退化均不超过2个百分点（最大1.72）。
这支持本seed上的额外SFT续训有探索性收益，不代表多seed/Test上的提升已成立。

加权组相对均匀组：Plant primary仅+0.35个百分点，short仅多正确1/382条；
总体-0.63个百分点、CDDM来源-1.60个百分点。
相对起点，CDDM task0下降6.00个百分点、task1下降2.35、task5下降2.10，
超过预注册任务保护线。相对均匀组，task0下降6.10、task5下降2.30个百分点。

预注册检查：

- weighted vs baseline：Plant gain、overall、short检查通过；CDDM task保护失败。
- weighted vs uniform：Plant gain>=2个百分点与overall检查失败，CDDM task保护失败；short通过。

**本轮加权方案判为未通过，保留负结果，不采用、不自动合并。**
均匀续训是本次对照中更稳的候选，仅作一个seed/已消费Development上的观察；
它不是本轮预注册的自动晋级方案，仍需另行验证，不自动评测Test或启动下一轮。

结果与证据hash：`experiment_results/agrimoe_task_weighted_sft_20261030_v1_result.json`。
历史baseline、两组checkpoint、全部逐样本证据保留在本地ignored outputs，未提交权重或原始答案。
