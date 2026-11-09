# 旧池 LoRA：13:87 对照与25:75候选（GPU5/6）

用户于2026-11-08同意继续25:75配比实验，并明确要求直接挂GPU运行。
本轮新注册`agrimoe_lora_dataset_balance_20261108_gpu56_v2`，独立分支与stacked Draft PR，
依赖PR40。两组独立单卡并行，不是单组内DDP；不改历史分数或冻结计划。

## 假设与固定合同

PR40的50:50组CDDM升至73.06%，但Plant primary降至55.48%，
相对13:87对照总体仅+0.17pp，数据集/短答案/任务保护失败。
本轮检验中间配比25:75能否保留更多Plant收益并改善总体指标，不假定25:75已最优。

|项目|control GPU5|candidate GPU6|
|---|---|---|
|起点|原正式seed20261052 candidate|相同，不接未晋级模型|
|可训练参数|仅原3686400个LoRA参数|相同|
|数据池|原11999 CDDM +12000 Plant|相同，没有新增样本|
|CDDM曝光|11999|23000|
|Plant曝光|80000|68999|
|总曝光/更新|91999 /2875|相同|
|有效batch|32，末批31|完整批8 CDDM+24 Plant；末批8+23|

control完整复用PR39/40的13:87旧池顺序；candidate以1条CDDM接3条Plant交错。
沿用最大余数task配额及task内循环，保持各数据集内部task比例到整数取整误差，
每个task与理想配额相差不到一条。源/任务时间位置、重复次数不同，不能称逐位置匹配。
更新及曝光相同不代表token/FLOPs相同。

fresh AdamW、LR1e-5、WD.01、betas(.9,.999)、eps1e-8、clip1；
micro1/accumulation32；原完整答案max256+EOS，CE+.1原语义项；
eval-with-grad BF16、strict-v1、fixed final，冻结bridge/residual/所有非LoRA参数。
原语义项在LoRA-only下没有可训练视觉路径，保留原合同。
相同prompt/scorer、greedy/min1/max96/batch1、2283条已消费Development。

## 本轮预注册门槛

沿用PR40的七项balance检查，不因观测本轮成绩放宽：

- 候选总体dataset×task宏primary及micro primary均不低于本轮control。
- 每个数据集primary相对control下降不超过2pp。
- Plant短答案准确率相对control下降不超过2pp。
- Plant primary相对baseline至少+2pp。
- CDDM primary相对baseline下降不超过2pp。
- 每个dataset×task primary相对baseline及control下降不超过5pp。

primary在generation使用Token F1、short使用task correctness，scorer不变。
一个seed、已消费Dev，仅探索；没有独立确认、晋级或SOTA结论，不自动合并。

## 资源、执行与审计

GPU5/control UUID `GPU-6277c062-34f6-99c8-c94b-728ea2a63b82`；
GPU6/candidate UUID `GPU-fea86bbe-0cbb-b012-7030-805976d5eb9a`。
启动时无compute apps且每卡空闲≥24000MiB；每卡allocator cap20GiB。
不干预其他任务。每worker/controller最多36小时，双卡预约上限72GPU小时；
参考上轮实际22.5小时，预计约22–24小时，受负载和序列长度影响。

全轮5750updates、183998exposures/backwards/training LM forwards、9132generations
（各卡baseline+final）、193130Stage2 forwards、generation LM forwards≤876672。
零自动重试、额外seed/epoch、Test/Native、自动下一阶段或合并。

CPU重新检查原23999样本目标token/EOS、视觉哈希/task/有限性，拒绝扩充池索引，
重建两组完整计划；核对Train/Dev实际视觉张量精确交叠为0。
没有新增感知近重复审计，不能将已有身份及exact边界说成独立确认。

各卡完整新baseline封存后比较初始完整模型指纹、原推理输入和输出，完全一致才释放训练。
失败/超时只停止本控制器启动的worker进程组，保留证据，不自动重试。
每步fsync目标/loss/optimizer报告；每256步及最终保存bank/optimizer/RNG/位置及哈希。
两组真实成功receipt和joint seal之后，CPU核验target/loss、冻结bank、optimizer步数、
strict设置、periodic/final checkpoint、预算与资源，再评分。
源码/config/plan哈希在首次模型执行前冻结，运行中禁止修改scripts/agrimoe/tests。

入口：

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
/home/remote/anaconda3/envs/GFM/bin/python -u -m scripts.run_agrimoe_lora_scale_v1 \
  --mode run \
  --config configs/development/agrimoe_lora_dataset_balance_20261108_gpu56_v2.json \
  --config-sha256 <本轮冻结SHA256>
```

测试、冻结哈希、PR及实际启动记录完成后追加；不预填成功或模型分数。

## CPU检查和冻结记录

239项相关CPU测试通过，包括新配比、旧注册兼容性、真实子进程GPU5/6环境及receipt、
AdamW/部分累积/checkpoint、strict/target/freeze回归；完整CI未核验。
ruff、format、编译及diff检查通过；实际CPU数据合同通过，Dev视觉张量精确交叠为0。
prepared数据冻结后已重建验证；尚未启动GPU，不预填训练/审计通过。
源码tree SHA `3e616bbeeee03ef858b6435a73a686628fdcc8f948d071ec07bd99de6b4b62b6`；
运行配置SHA `1b135f1551f490d81348cd22372d0da98f287fc2528c9568d4a6c160ee8de152`。
预检汇总见 `experiment_results/agrimoe_lora_dataset_balance_20261108_gpu56_v2_preflight.json`。

## 实际启动记录

独立Draft PR #41：https://github.com/Lucien-Nova/AgriMOE/pull/41（依赖PR40）。
实际worker启动时间：2026-11-08T15:10:47.828242+08:00（北京时间）。
控制器PID3323100，GPU5/control PID3327317，GPU6/candidate PID3327319。
源码提交b2d9d45；控制提交61ab710；计划SHA
`2ac51a02693bd530acefd98a2232e4dc364834e8ef703f18c6cd6d4e7fc28bdf`。
实际控制器完整preflight通过后启动两组，启动时均无compute apps且满足显存空闲门槛。
两进程CUDA_VISIBLE_DEVICES分别为注册GPU5/6 UUID，CUBLAS=:4096:8。
当前初始化及准备fresh baseline；完整strict快照、跨卡baseline一致性和效果审计待完成。
运行期间不改scripts/agrimoe/tests，后续只追加文档与聚合结果。
启动汇总见 `experiment_results/agrimoe_lora_dataset_balance_20261108_gpu56_v2_launch.json`。

两组模型权重现已加载，setup实际快照核实strict deterministic、CUBLAS=:4096:8、
math SDPA及关闭flash/mem-efficient/TF32；两组完整初始模型指纹相同，
均为 `4e6c03eab79a49e8704af441269cbb4a66e5c1f0a9a7622f412d23d7669fe371`。
当前进入fresh baseline阶段；完整baseline一致性需2283条封存后验证，尚未释放梯度更新。

## 完成结果（2026-11-09）

实际联合CPU审计于 2026-11-09T12:27:56.497497+08:00 完成，状态CPU_AUDIT_PASS，7/7预注册门槛通过。两组均完成2875次有效更新、91999次训练曝光与2283条最终Development生成，实际退出码均为0。

| 指标 | 原始基线 | 对照13:87 | 候选25:75 |
|---|---:|---:|---:|
| 总体宏主指标 | 57.06% | 64.27% | 64.36% |
| 总体微主指标 | 56.71% | 64.04% | 64.12% |
| CDDM Token F1 | 69.88% | 68.68% | 70.15% |
| Plant主指标 | 43.88% | 59.54% | 58.24% |
| Plant Token F1 | 46.78% | 61.44% | 60.18% |
| Plant短答案正确率 | 60.47% | 68.85% | 68.06% |

候选相对对照：宏主指标+0.0978pp、微主指标+0.0746pp、CDDM+1.4787pp、Plant主指标−1.2920pp、Plant短答案正确率−0.7853pp。CDDM有所改善，Plant仍有小幅退化；总体提升很小，不作为稳定优势或SOTA证明。所有任务相对基线/对照的退化均在预注册5pp范围内。最后100步平均loss：control0.67183159，candidate0.67337819；候选最低单步均值0.48623338（update2695）。

根据用户要求，GPU5/control与GPU6/candidate分别在update1024/1536有意中断，01:46在GPU0/1恢复；迁移实现与证据见PR42。原工作区的中断/失败receipt完整保留；完成结果来自迁移工作区的联合seal与audit，不将原中断运行记作成功退出。两个恢复bank/AdamW/RNG均精确匹配；两臂合计额外在途计算上界3次micro，丢弃已完成optimizer更新为0。保守receipt累计40.20GPU小时，包含迁移等待。

重复control的完整metrics、reports哈希、最终预测哈希、LoRA指纹与完整最终模型指纹均与PR40精确一致；这是执行一致性证据，不是新seed确认。

聚合结果：`experiment_results/agrimoe_lora_dataset_balance_20261108_gpu56_v2_result.json`。规范运行目录：`/home/remote/lichen/code/AgriMoE/.worktrees/lora-checkpoint-migration-20261108/outputs/agrimoe_lora_dataset_balance_20261108_gpu56_v2`。一个seed、已消费Development、未匹配token/FLOPs、未新增近重复审计；完整CI未核验。不读取新Test/Native，不自动追加训练、晋级正式模型或合并。结论为通过本轮开发筛选，保留供后续验证。
