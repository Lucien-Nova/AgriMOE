# 单步更新稳定性诊断入口 v1

## 状态

真实入口：`python -m scripts.diagnose_agrimoe_update_stability_v1`。
配置：`configs/development/agrimoe_update_stability_20261019_v1.json`。
控制计划：同级控制仓库的 `plans/update_stability_20261019_v1.json`。
入口、CPU单测及本机资产哈希核验已实现；没有运行真实模型，不声称完成GPU兼容性验证或修复模型。
执行与审批开关仍为false，GPU UUID为空。不得直接把此配置当作获批实验。

复用经SHA固定的历史pair/crop/label-blind函数，不调用旧snapshot链，不读取封存Test/Native资产。
这不是自包含公开数据实验：必须保留配置绑定的本地pack、parent、基座与历史辅助代码。
`--mode validate`只查路径/合同；加`--verify-assets`才复算SHA，均不load模型或反序列化Train pack。

## 完整计算预算

每臂（独立恢复parent、相同seed、fresh AdamW）：

1. 更新前：correct、correct replay、zero、wrong，各两pair、每pair两图两答案。
2. 训练：两pair，每pair一个micro-loss，除以2累积；只更新bridge一次。
3. 更新后：correct、zero、wrong各一次，固定单步checkpoint，不按指标选模。

|sample操作|每臂|两臂总计|
|---|---:|---:|
|正图训练曝光|4|8|
|optimizer updates|1|2|
|backward calls|2|4|
|训练Stage2 sample-forward|4|8|
|训练teacher-forced LM sample-forward|8|16|
|评估Stage2 sample-forward|28|56|
|评估teacher-forced LM sample-forward|56|112|
|Stage2总sample-forward|32|64|
|teacher-forced LM总sample-forward|64|128|
|自由生成|0|0|
|重试|0|0|

以上是样本前向计数，不是Python函数调用数或独立样本数；不宣称FLOPs匹配。
正确图重复测量逐matrix cell用atol=rtol=1e-5校验，失败则在训练前终止。
正图crop CE delta是本轮主指标；正确/零/错图只保存两答案的原始loss矩阵。
不做八候选排序、开放生成或Dev/Test评分，不以此声称图像理解或泛化提高。

单GPU worker从进程启动起1800秒硬超时（包含加载、校验、测量、保存），最多0.5 GPU-hour。
超时直接杀掉本次独立进程组；launcher收到Python中断也清理自己的进程组，不终止其他用户进程。
驱动调用不可中断、系统调度/进程回收可产生少量墙钟退出延迟，不保证毫秒级计费上限。
默认GPU需空闲，min24,000MiB free、PyTorch allocator cap20GiB；cap不涵盖驱动等全部进程显存。
不继承历史GPU0共享授权；必须为新配置明确GPU UUID和共享政策。

## 当前可执行的只读命令

在目标AgriMoE源码根目录执行：

```bash
CUDA_VISIBLE_DEVICES='' /home/remote/anaconda3/envs/GFM/bin/python \
  -m scripts.diagnose_agrimoe_update_stability_v1 \
  --mode validate \
  --config configs/development/agrimoe_update_stability_20261019_v1.json \
  --verify-assets

CUDA_VISIBLE_DEVICES='' /home/remote/anaconda3/envs/GFM/bin/python \
  -m pytest -q tests/test_diagnose_agrimoe_update_stability_v1.py \
  tests/test_w35_update_mechanics.py
```

## 获批后的执行合同（本轮不执行）

1. 明确授权数据、两臂一步更新、全部预算、GPU UUID/内存/共享政策；复核当前单步实验不重复历史失败。
2. 冻结新配置：execution_enabled/approved_by_user需与真实用户授权一致，填写resource.gpu_uuid。
   若该版本已正式注册则新建版本，不原地改冻结注册。草案尚未冻结可在review阶段修订。
3. Python源码有变化时重算source_tree_sha256；配置不含自己的SHA，避免循环依赖。
4. 控制计划记录runtime_registration_sha256，launcher核验它与实际配置SHA一致。
   两个仓库相关源码/计划均经审查并获准提交，不能自动提交。launcher拒绝相关未提交变更。
5. `run`模式必须提供`--config`、真实`--config-sha256`、`--authorize-gpu-uuid`；
   两臂在同一个受限worker中执行，不支持临时单独追加某一臂。环境与工作目录由launcher固定。
6. run成功后独立CPU执行`audit`模式，显式提供相同配置和SHA；不重新运行GPU。

run不自动意味着audit通过；mode worker是内部入口，不是绕过审批/超时的使用方式。
summary和权重不上传Git，需另生成经审查汇总。父进程记录项目commit、控制commit、计划SHA和配置SHA。

## 审计与解释限制

运行时检查活跃名单/新optimizer、有限loss/grad/state、冻结完整state指纹、每臂重置与准确计数。
记录clip前后范数、实际参数更新范数/比例、零更新比例、参数/梯度/optimizer-state dtype。
aux0时task/concept辅助head可能无梯度：记录具体名单并确认这些参数未更新，不要求每个可训练参数均有梯度；全部无梯度则拒绝。
零更新是诊断结果，不作为通过或改善证据。

测量、两臂small checkpoint及实际预算先seal，之后才生成summary。
CPU audit独立复算seal、loss delta、两臂小checkpoint全部keys/dtype/shape/finite、
非活跃small tensors不变、更新量与初始active指纹。
完整基座不另存，完整frozen不变性只能依赖运行时指纹；审计不冒充CPU重载完整基座或重放GPU。
GPU forward/backward实际次数也依赖冻结程序的运行时计数，不是外部硬件测量。

更小步长的delta更好只支持本起点一步敏感性；既不解释全部32步退化，也不证明降LR能修复。
本轮promote恒false，没有SOTA、独立确认或正式模型替换动作。
