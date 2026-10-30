# 匹配预算的任务加权 SFT 续训（关闭态草案）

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
3. 使用当前冻结checkpoint在原2283条Development上完整重放min1。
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
| generation requests（baseline+两组） | 6849 |
| Stage2 forwards | 23233 |
| generation LM forwards上限 | 657504 |
| 自动重试/自动下一阶段 | 0 |

## 固定描述性检查

weighted同时对baseline和uniform检查：Plant来源primary至少提高.02，
整体macro dataset-task primary不下降，Plant short task-correct不下降，
CDDM任一任务primary下降不超过.02。
主指标沿用原Development scorer：generation为token F1、short为task-correct。
这些是已消费Development上一个seed的研究筛选，不是SOTA或独立确认门槛；
通过也不自动合并、扩seed、评测Test、SFT追训或DPO/GRPO。

## 执行状态与验证

`execution_enabled=false`、`approved_by_user=false`；GPU UUID暂为null。
本轮开发/PR获用户同意，真实训练设备与资源预算仍需单独确认，不能继承已结束Test pilot授权。
提议shared20GiB、启动空闲24000MiB、单worker、最多24小时、零自动重试。
当前无真实GPU训练或新性能分数。

108项相关CPU测试通过（含实际CPU AdamW、采样不读取答案、两组相同residual白名单、
预算/目标/冻结与失败拒绝回归），14条既有warning。真实资产CPU preflight通过；
Ruff和py_compile通过。完整CI和真实GPU行为未宣称通过。

运行工作区：`/home/remote/lichen/code/AgriMoE/.worktrees/task-weighted-sft-20261030-v1`。
原项目只读资产root：`/home/remote/lichen/code/AgriMoE/AgriMoE`。
新模块：`scripts.train_agrimoe_task_weighted_sft_v1`，支持validate/preflight/run/worker/audit。
注册：`configs/development/agrimoe_task_weighted_sft_20261030_v1.json`。

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /home/remote/anaconda3/envs/GFM/bin/python -m scripts.train_agrimoe_task_weighted_sft_v1 \
  --mode preflight --config configs/development/agrimoe_task_weighted_sft_20261030_v1.json \
  --config-sha256 eff73887dab386c26ff262e737b06d78ef60ae3bdf5c7a245b1e808eea21cb7d \
  --asset-root /home/remote/lichen/code/AgriMoE/AgriMoE
```

原始答案、逐样本预测、权重和receipts只存本地ignored outputs；Git保存源码、注册与经审查汇总。
