# LoRA-only下Plant生成任务曝光的匹配对照

2026-11-03用户要求启动上一轮提出的新训练。绑定空闲GPU0 UUID
`GPU-cda6fe81-63da-c256-362d-226bd355b6e1`，启动前重验无计算进程、空闲至少24000MiB，
20GiB allocator cap、单worker串行两臂、包含加载/生成/训练/封存最多43200秒，零重试。
不干预其他任务；完成后自动CPU审计，不自动扩seed、追训、Test/Native或合并。

## 科学合同

PR #33诊断表明Plant生成任务词汇覆盖低、LoRA-only收益有限，而不是普遍受96-token上限影响。
本轮仅检验Plant内部采样分布，不能把词汇指标直接等同于事实或视觉理解能力。
两臂均从原seed20261052正式candidate最终checkpoint开始，只训练相同3686400个LoRA参数，
bridge/direct residual与其余参数冻结。不从未晋级的上一轮LoRA checkpoint继续训练。

|每臂/每批项目|control|candidate|
|---|---:|---:|
|CDDM每批|16|16|
|Plant task0/3/4/5各自每批|2|3|
|Plant task1/2各自每批|4|2|
|CDDM总曝光|2048|2048|
|Plant生成任务总曝光|1024|1536|
|Plant短答案总曝光|1024|512|
|更新/唯一Train曝光|128/4096|128/4096|

两臂Plant来源占比均50%，CDDM每次更新的样本集合相同，control逐条重放上一轮Train流。
只用来源/task元数据和固定seed选择，不根据答案、长度或Dev错题选样。
唯一臂间因素为Plant任务配额；答案长度分布不同，不声称FLOPs匹配。

两臂共同保持micro1×accum32、fresh AdamW、LR1e-5、WD.01、betas(.9,.999)、eps1e-8、clip1，
eval-with-grad/BF16、原答案packing256+EOS、原CE+.1 Train-only视觉语义项。
由于两臂视觉路径冻结，视觉辅助项均不向其更新参数提供梯度。
原prompt/scorer、greedy/min1/max96/batch1及固定最终checkpoint不变。
只读原23999 Train/2283已消费Development；不修改标签、访问Test/Native或引入新训练数据。

## 两道执行重放门槛

1. baseline完整state指纹与封存起点一致，2283条min1字符串逐条一致后才训练control。
2. control最终bank逐tensor精确等于PR #32 LoRA候选，最终2283条输出也逐条一致，
   才写入`control_replay.json`并开始candidate。不使用容差放宽或事后挑checkpoint。

第二道门槛发生在control更新与生成之后；失败保留已消费预算，不伪装成零forward初始化失败，
不自动重试或执行candidate。它重放的是探索性对照，不将未晋级模型变成正式参考。

## 训练与封存链路

独立入口`scripts/train_agrimoe_content_replay_sft_v1.py`基于已验证的有界worker链路，
新增每臂独立采样与目标重建、两臂LoRA白名单、精确control bank/输出重放门槛。
历史runner及注册不改。每臂恢复相同起点并新建优化器，保存冻结指纹、实际原答案/EOS/
视觉/语义目标、loss、128次连续step和optimizer states。

worker将14项测量证据（含control replay标志、baseline、两臂bank/预测、references、
training receipts、trace、runtime）联合seal后退出。launcher拥有单worker lease，
记录实际exit/耗时/provenance/seal hash；超时/中断只终止其自身worker组，失败禁止评分。
CPU auditor先验receipt和joint seal，再逐臂重建各自Train流及目标、优化器/冻结bank/预算，
重验control精确重放后使用原scorer评分。独立CPU证据审计不是完整GPU重放。

候选需同时相对baseline和control：总体macro/micro不降、Plant主指标提升至少.02、
short不降、每个CDDM任务退化≤.02。保持原门槛，不因上一轮小幅提升放宽；
全部seed和负结果保留，通过也不自动晋级/合并或追加其他seed。

|整轮预算|上限|
|---|---:|
|optimizer updates|256|
|Train曝光/backward/teacher LM forwards|8192|
|generation requests：baseline/control/candidate各2283|6849|
|Stage2 forwards|15041|
|generation LM forwards|657504|
|worker墙钟时间|43200秒|

## 验证与运行

140项相关CPU回归通过，其中新入口58项；覆盖真实CPU反向传播/AdamW、两臂均冻结视觉参数、
fresh optimizer、各臂不同流的独立原目标/EOS/visual重建、错臂receipt拒绝、control输出或
1e-6权重漂移拒绝、资源/预算/trace/seal拒绝、实际CPU子进程退出/超时/信号/缺seal、
只读元数据采样及control旧流复现。原训练损失计算复用历史函数，CPU模型测试替换loss以验证
真实优化器和白名单，不冒充完整实际模型的GPU结果。

真实CPU资产预检通过：23999 Train、2283 Development、两臂128批、历史2283 control输出，
包括上一轮注册/receipt/seal/audit验证。Ruff/py_compile/diff通过；完整CI尚未核验。
GPU模型结果与CPU运行末尾审计尚未产生，不预填成功。

本轮独立stacked Draft PR依赖PR #33，输出新建，不覆盖历史产物。
运行后不要修改该worktree的scripts/agrimoe/tests源码，以保持运行末尾tree hash一致。

源码tree SHA256：`1f9c88d361fa09bb8de2240fb39b2cc83c7573b66de81beeb9fc8f7ae5f9de6e`。
注册SHA256：`0c230faa88c93435419bbbef2910ddcb1d038a7ec429c0c8caa439049a908ecb`。

```bash
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /home/remote/anaconda3/envs/GFM/bin/python -u -m scripts.train_agrimoe_content_replay_sft_v1 --mode run --config configs/development/agrimoe_content_replay_sft_20261103_v1.json --config-sha256 0c230faa88c93435419bbbef2910ddcb1d038a7ec429c0c8caa439049a908ecb --asset-root /home/remote/lichen/code/AgriMoE/AgriMoE
```

运行目录：`/home/remote/lichen/code/AgriMoE/.worktrees/content-replay-sft-20261103`。
输出：`outputs/agrimoe_content_replay_sft_20261103_v1`。
