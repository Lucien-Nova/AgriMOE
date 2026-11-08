# 旧数据池 LoRA：13:87 与 50:50 数据集平衡对照

用户于2026-11-06同意执行配比对照，并允许多卡运行。
本轮两组独立单卡并行：GPU0/control、GPU1/candidate；不是单组内DDP。
独立分支，stacked on PR #39；不修改历史注册、分数或门槛，不自动合并。

## 假设及与上轮的区别

上轮旧池重复训练的总体宏primary为64.27%、Plant59.54%、CDDM68.68%，
优于扩充80k图像组，但训练曝光为CDDM11999/Plant80000（约13:87）。
本轮检验同样预算下提高CDDM曝光、平衡两数据集，是否改善总体表现且保留Plant收益。
两组均从原正式seed20261052 candidate开始，不从上轮未晋级模型续训。

|项目|control / GPU0|candidate / GPU1|
|---|---|---|
|可训练范围|仅原3686400个LoRA参数|相同|
|原数据池|11999 CDDM +12000 Plant|相同，没有新增样本|
|CDDM曝光|11999|46000|
|Plant曝光|80000|45999|
|总曝光 / 更新|91999 /2875|相同|
|micro / accumulation|1 /32；末批31|相同|
|采样顺序|完整复用上轮control旧池顺序|交替CDDM/Plant，完整批16+16，末批16+15|

candidate各数据集内部task曝光按control的全程比例，用最大余数法取整，
每个task与理想比例相差不到一条。task内沿原control子序列循环，平滑安排task顺序。
数据集配比改变使源/任务的时间位置及样本重复次数必然不同；不声称逐位置匹配。
保持原数据集内部任务**比例**，并非改成各任务均匀采样；不假定1:1已经最优。
有效batch、更新数匹配，不代表token/FLOPs匹配。

fresh AdamW、LR1e-5、WD.01、betas(.9,.999)、eps1e-8、clip1；
原完整答案max256+EOS、CE+.1原语义项、eval-with-grad BF16、strict-v1、fixed final。
bridge/residual/非LoRA冻结；语义项在LoRA-only下无可训练视觉路径，保持原合同。
原prompt/scorer、greedy/min1/max96/batch1和2283条已消费Development不变。

## 新注册效果判据

这是一轮新的取舍实验，不追溯修改PR39的失败决定。
候选需同时满足：

- 总体dataset×task宏primary及micro primary均不低于本轮control。
- 每个数据集primary相对control下降不超过2pp。
- Plant短答案准确率相对control下降不超过2pp。
- Plant primary相对本轮baseline至少+2pp。
- CDDM整体primary相对baseline下降不超过2pp。
- 每个dataset×task的primary相对baseline及control下降不超过5pp。

generation primary为Token F1，short为task correctness；不改scorer。
即便通过也只支持后续研究：单seed、已消费Dev，无独立确认，不晋级或宣称SOTA。

## 数据、执行和审计

复用已审计旧Train池；逐条重新核验23999条原始目标token/EOS、视觉哈希、task与有限性。
prepared数据只包含原23999条，拒绝新增80k池索引；两组完整计划确定性重建。
核对当前Dev实际视觉张量精确交叠为0；没有新做感知近重复审计。
Test/Native/独立确认不可访问，原问题、答案、references、预测及权重仅存本地。

沿用PR39双worker：各卡生成完整新baseline、封存后比较完整模型指纹及输入/输出，
一致才释放训练；失败/超时只停止本控制器启动的进程组，保留所有证据，不重试。
每步fsync receipts/reports，每256步及最终保存bank/optimizer/RNG/数据位置及哈希。
两组真实成功receipt后联合seal；CPU核验全部target/loss、冻结bank、optimizer步数、
periodic/final checkpoint、strict设置、资源和forward计数，再评分。

GPU0 UUID `GPU-cda6fe81-63da-c256-362d-226bd355b6e1`；
GPU1 UUID `GPU-abd59f3c-32e3-aeca-8b87-94720edc5d25`。
要求启动时无compute apps、每卡空闲至少24000MiB；每卡allocator cap20GiB。
不终止或迁移他人进程。每worker/controller最多36小时，两卡预约上限72GPU小时。
经验预计两组并行约20小时，实际取决于序列长度及共享机器负载。

全轮5750次更新、183998曝光/backwards/training LM forwards，9132次生成
（各卡baseline+final），193130次Stage2 forwards，generation LM forwards≤876672。
零自动重试、额外seed/epoch、Test、Native、下一阶段训练或自动合并。

入口：

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
/home/remote/anaconda3/envs/GFM/bin/python -u -m scripts.run_agrimoe_lora_scale_v1 \
  --mode run \
  --config configs/development/agrimoe_lora_dataset_balance_20261106_gpu01_v1.json \
  --config-sha256 <本轮冻结配置SHA256>
```

具体CPU检查、提交/哈希、PR及真实启动状态将在完成后追加；未启动不预填运行或分数。

## 已完成的CPU预检

220项相关CPU测试通过；ruff、format、编译及diff检查通过，完整CI未核验。
实际旧池target/visual/task及有限性通过，Dev视觉张量精确交叠为0。
新prepared数据已冻结并确定性重建，control与上轮旧池顺序完全一致。
源码tree SHA `ff280039b1765733be4aa5db1ad138e71c2a112b8ae184f6cc67159be02dd884`；
运行配置SHA `1787b474035a35603a2f4ad6f406ea1a08a94a4c72df7e2ee74f8e6da00a2fe3`。
预检记录见 `experiment_results/agrimoe_lora_dataset_balance_20261106_gpu01_v1_preflight.json`；此时尚未启动GPU。

## 实际启动记录

独立Draft PR #40：https://github.com/Lucien-Nova/AgriMOE/pull/40（依赖PR39）。
北京时间2026-11-06 11:45:38两个worker实际启动，控制器PID3357135；
GPU0/control PID3365169，GPU1/candidate PID3365237。源码提交4649455；
控制提交ebb456c；计划SHA `0a5d1db16ff483e3ec5822add9a11857b0b8a8ea6ddcbf023e3508b58fa21dc8`。
首次独立preflight曾因compute-app占用拒绝，当时未创建运行目录或启动模型；
随后独立查询两卡均为空，实际控制器完整preflight通过后才spawn workers。
已核实两个存活进程的CUDA_VISIBLE_DEVICES分别绑定注册UUID，CUBLAS=:4096:8。
当前初始化并准备新的baseline，完整strict快照/跨卡baseline一致性及训练结果待完成。
运行期间禁止修改scripts/agrimoe/tests源码树；后续仅追加文档和聚合结果。
启动汇总见 `experiment_results/agrimoe_lora_dataset_balance_20261106_gpu01_v1_launch.json`。

两卡setup现已核实：完整初始模型指纹相同，strict deterministic、CUBLAS=:4096:8、
math SDPA、关闭flash/mem-efficient/TF32均符合注册。两组均已实际生成至少100条baseline；
跨卡完整baseline一致性将在各自2283条封存后检查，梯度更新尚待该屏障释放。

## 完成结果（2026-11-07；2026-11-08归档）

两组均完成2875次更新、91999次训练曝光及2283条最终Development生成，实际退出码均为0。
control用时81263.74秒（22小时34分24秒），candidate用时80975.33秒（22小时29分35秒），
合计约45.07 GPU小时，未超36小时/worker、72 GPU小时总预约预算。
两组receipt于北京时间11月7日10:20:03落盘，CPU审计于10:23:16完成，`CPU_AUDIT_PASS`。
联合/worker/training seals、final checkpoint哈希和实际receipt已复核，不重跑或覆盖审计。

下表为百分数。primary在generation使用Token F1、short使用task correctness；
总体宏按dataset×task聚合，数据集primary及Token F1按各自样本聚合。

|指标|共同训练前baseline|control 13:87|candidate 50:50|
|---|---:|---:|---:|
|总体宏primary|57.06|64.27|64.43|
|总体micro primary|56.71|64.04|64.15|
|CDDM primary / Token F1|69.88|68.68|73.06|
|Plant primary|43.88|59.54|55.48|
|Plant Token F1|46.78|61.44|57.46|
|Plant短答案准确率|60.47|68.85|65.71|

candidate相对control总体宏+0.17pp、micro+0.11pp、CDDM+4.39pp，
但Plant primary-4.05pp、短答案-3.14pp。CDDM六个任务均提升，Plant六个任务均下降；
Plant task0/task5分别-6.59/-5.33pp，超过新注册5pp任务保护阈值。
相对原始baseline，candidate的12个任务均提升；这不抵消相对强control的Plant退化。

新注册7项检查4项通过：总体macro/micro不低于control，以及两项baseline门槛。
失败3项为对照数据集下降≤2pp、短答案下降≤2pp和任务下降≤5pp。
决定`rejected`、`registered_checks_pass=false`，保留取舍结果，不晋级或自动合并。
本轮说明1:1采样可恢复并改善CDDM，但未保留足够Plant收益；0.17pp总体差异
只来自一个seed和已消费Dev，不能据此宣称稳定优于control。

|总训练loss（每update内micro loss均值）|control 13:87|candidate 50:50|
|---|---:|---:|
|最初100步平均|1.086683|0.871058|
|最后100步平均|0.671832|0.633786|
|单步最低|0.290759（1136步）|0.368507（2848步）|
|最后一步|0.759902|0.657561|

两组数据集权重不同，不能只用训练loss比较生成质量或推断后续收敛下限。
本轮control与PR39 control的完整指标、训练reports哈希、最终LoRA指纹、
完整最终模型指纹及预测文件哈希全部一致，支持配比对照的实现正确性；不是新seed确认。

实际全轮5750次更新、183998次backward/training LM forward、9132次生成、
193130次Stage2 forward、223588次generation LM forward，均在注册范围内。
结果及源产物哈希见
`experiment_results/agrimoe_lora_dataset_balance_20261106_gpu01_v1_result.json`。
只追加聚合结果与文档，不改模型代码、配置、冻结计划或历史结果；未启动后续训练。
