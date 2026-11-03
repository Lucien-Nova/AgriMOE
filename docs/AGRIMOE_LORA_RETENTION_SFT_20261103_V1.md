# 匹配训练流的完整更新与LoRA-only保持对照

用户于2026-11-03批准按上一轮方案寻找空卡启动。当前选择GPU0 UUID
`GPU-cda6fe81-63da-c256-362d-226bd355b6e1`：无计算进程、空闲45474MiB。
启动前重新检查无计算进程和空闲至少24000MiB，分配器上限20GiB。
单worker串行两臂，整轮worker最多43200秒，零自动重试；不干预其他进程。

## 假设与边界

PR #31的离线诊断显示：实际答案/EOS监督一致、Plant曝光约50%，
但续训后Plant task1及CDDM task2内容匹配退化，不支持主要归因于输出啰嗦。
本轮检验同一short+replay流上，冻结bridge/residual、仅更新LoRA，
是否比完整更新更能保持已有能力并提高Plant表现。
这是训练更新范围的对照，不能证明唯一根因或简单认定此前训练不足。

依赖未合并PR #31，使用独立分支与worktree；历史注册、源码和产物保持原样。
固定seed20261052（按seed顺序先做），从其已审计的正式direct residual最终candidate开始。
不挑seed，不继续使用被拒绝的均匀续训checkpoint。只读原23999 Train和2283已消费Development，
不读Test/Native，不自动扩seed、追训、转DPO/GRPO或合并。

## 固定科学合同

|项目|control|candidate|
|---|---|---|
|可训练范围|bridge+LoRA+direct residual|仅LoRA，bridge/residual冻结|
|初始化、Train流、监督、预算|相同|相同|
|每臂更新/曝光|128 /4096|128 /4096|
|micro×accumulation|1×32|1×32|
|优化器|fresh AdamW；shared LR1e-5、residual LR1e-3|fresh AdamW；LoRA LR1e-5|
|其他设置|WD.01、betas(.9,.999)、eps1e-8、clip1、eval-with-grad BF16|相同|

共同每批16 CDDM、Plant task1/2各4、Plant task0/3/4/5各2。
每臂内部4096条唯一Train曝光，CDDM50%、Plant short25%、其他Plant25%；
只按Train来源/task元数据与固定seed选择，不根据Dev错题或答案长短选样。
同预算与曝光不表示参数或FLOPs匹配。

原完整答案（原packing上限256）+EOS监督、CE+.1原Train-only语义项不变。
LoRA-only时视觉辅助项对冻结路径无梯度，这是更新范围变化的一部分，
不能把结果另称为单独辅助损失因子实验。原short标签不截短。
共同采样和较小共同预算与历史均匀续训不同；只能用本轮两臂比较解释更新范围，
不单独声称采样或预算的效果。

共同baseline一次、两臂固定最终checkpoint各一次：2283×3=6849条生成，
greedy/min1/max96/batch1，原prompt/scorer不变。baseline必须精确重放封存min1，
完整初始state指纹也必须匹配；否则训练前停止。

## 封存与审计

训练前保存baseline predictions/seal。两臂分别恢复同一初始完整state，
选定白名单后捕获冻结指纹；原训练函数每次新建AdamW，保存实际token/EOS、
视觉/语义目标、loss及连续step receipts。保存两臂bank和optimizer states。
worker联合封存baseline/control/candidate所有预测、references、请求trace、runtime和bank后退出。
CPU launcher保留真实exit code、耗时、源/config/控制计划hash、seal hash；
超时或中断仅终止其自身worker进程组，失败留档且不评分/重试。
可变supervisor状态用原项目atomic writer更新，冻结证据用exclusive writer新建。

CPU auditor在打开模型资产和评分前验证receipt/13项联合seal，重建Train流和原token/EOS/
视觉/语义目标、loss、每臂optimizer组/128次step、冻结bank及全量预算。
candidate必须保持bridge和residual逐位相等；全部条件通过后才使用原scorer评分。
这是CPU证据/bank审计，不是完整独立GPU重放。

候选同时相对baseline及control检查：总体macro和micro不降、Plant primary增益≥.02、
short不降、每个CDDM任务下降不超过.02。全部通过也不自动晋级或扩seed；
已消费Development只作探索证据，不宣称独立确认或SOTA。

|整轮预算|上限|
|---|---:|
|optimizer updates|256|
|Train曝光/backward/teacher LM forwards|8192|
|generation requests|6849|
|Stage2 forwards|15041|
|generation LM forwards|657504|
|worker wall seconds（含生成/封存）|43200|

## 验证与运行

141项相关CPU回归通过，其中新入口47项：真实小模型的原训练循环/反向传播/AdamW、
fresh状态、LoRA-only冻结与辅助梯度范围、源/资源/预算拒绝、真实CPU子进程退出/超时/
信号/启动失败/缺seal、封存漂移拒绝、控制器信号处理、原答案/EOS合同和共同采样。
真实资产CPU预检通过（23999 Train/2283 Development/128批）；Ruff/py_compile/diff通过。
完整CI与GPU性能结果不预填。运行后worker自动接CPU audit，无需另启评分任务。

源码tree SHA256：`c839d719bdbba5df4f6b0e335f8953237d8a44289af411ae9df847a4fe532ffe`。
注册SHA256：`53d411203899355221e61190989f26f1a9e29ada73a67d359ec25b7834982f1e`。

```bash
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /home/remote/anaconda3/envs/GFM/bin/python -u -m scripts.train_agrimoe_lora_retention_sft_v1 --mode run --config configs/development/agrimoe_lora_retention_sft_20261103_v1.json --config-sha256 53d411203899355221e61190989f26f1a9e29ada73a67d359ec25b7834982f1e --asset-root /home/remote/lichen/code/AgriMoE/AgriMoE
```

运行工作区：`/home/remote/lichen/code/AgriMoE/.worktrees/lora-retention-sft-20261103`。
输出：`outputs/agrimoe_lora_retention_sft_20261103_v1`。

## 完成结果（2026-11-03）：审计通过，未达到晋级门槛

worker于北京时间约16:53退出0，耗时17898.84秒（4小时58分19秒），
含模型加载、共同baseline、两臂训练/最终生成及封存，不等于GPU内核活跃时长。
CPU审计约17:00完成，`CPU_AUDIT_PASS`；两个进程均已结束，未重试或追加任务。

下表为固定seed20261052、同一2283条已消费Development上的结果。
总体主指标为12个dataset-task主分数的宏平均，generation采用Token F1、short采用task_correct。
来源指标和短答案指标按样本聚合；不是全量Test成绩。

|指标|续训前baseline|完整更新control|仅LoRA candidate|candidate−baseline（百分点）|
|---|---:|---:|---:|---:|
|总体macro主指标|57.28%|55.34%|57.91%|+0.63|
|总体micro主指标|56.93%|54.98%|57.56%|+0.63|
|CDDM Token F1|70.15%|69.02%|70.46%|+0.31|
|PlantExpertVQA主指标|44.07%|41.32%|45.01%|+0.94|
|Plant short正确率|60.99%|54.97%|63.61%|+2.62|

candidate相对control：总体macro +2.58、Plant +3.69、short +8.64个百分点。
candidate相对baseline，CDDM单任务最大下降仅0.21个百分点，保护线通过；
Plant task1/2分别由47.40%/74.74%提升至50.00%/77.37%。
完整更新control相对baseline的CDDM task2下降3.86个百分点，short下降6.02个百分点。

预注册candidate共10项检查（相对baseline/control各5项），9项通过。
唯一未通过项为Plant primary相对baseline增益至少2个百分点：实际仅0.9392个百分点。
相对control的5项均通过；不以超过已退化control替代相对原起点的门槛。
**本轮不晋级、不合并效果方案、不自动扩seed或追训。** 原参考模型保持不变，
同时保留LoRA candidate作为探索性产物及全部对照/负结果。

本seed的匹配对照支持缩小更新范围有助于保持能力这一研究方向，
并不证明bridge或residual单独造成退化、仅增加轮数就能解决问题，或已获得稳定泛化收益。
两者共同冻结还改变视觉辅助项梯度范围，可训练参数数不同；不作单一模块因果或FLOPs匹配声明。
尚无多seed验证、独立确认或统计显著性结论；不宣称SOTA。

实际预算256 optimizer updates、8192曝光/backwards/teacher LM forwards、
6849 generation requests、15041 Stage2 forwards、166564 generation LM forwards，均在上限内。
本次归档重新核验13项联合seal、receipt/config/provenance/audit hash、
相同Train流/每臂128步4096曝光，重算主指标汇总及预注册检查，一致。
只追加结果与文档，无训练代码改动；141项既有相关CPU测试记录不等于完整CI已通过。

Git结果：`experiment_results/agrimoe_lora_retention_sft_20261103_v1_result.json`。
保留完整逐任务主分数/变化、预算、checkpoint和证据hash；逐样本原文、token、weights只留本地。
