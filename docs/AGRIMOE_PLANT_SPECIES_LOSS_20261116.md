# 原分布植物识别监督权重对照

用户于2026-11-16明确要求继续并直接挂实验。上一轮名称频次采样已经CPU_AUDIT_PASS，但候选植物识别primary仅44.27%，对照51.04%，父模型54.17%；低频已见名称EM提高而高频名称明显退化。两臂的多词名称EM均17.39%。因此拒绝该采样配方，本轮返回原分布，检验“保持各名称频次而提高任务监督强度，能否恢复植物识别且保护其他任务”。这仍是探索性假设，不证明唯一模块或达到SOTA。

## 与历史实验的区别

2026-10-14 task_retention对task1的原始权重2.0实验使用另一父模型、512条Train/64更新、LR1e-4，更新bridge+LoRA+MoE，并非当前13:87父模型的LoRA-only原分布1.5权重对照。2026-10-30 task_weighted_sft同时改变来源和多个任务quota；2026-11-15名称采样改变task1内部字符串频次。本轮两臂完全相同逐条样本和位置，只改变固定归一化CE任务权重，不做名称重采样、不合并桥接模块更新、不扫权重/LR/seed。

## 运行合同

ID：`agrimoe_plant_species_loss_20261116_gpu56_v1`。从PR44建立新分支和独立stacked Draft PR。原注册、权重和输出保留；仅在新的worktree扩展runner，未修改旧实验的源码目录。

- 两臂初始化为同一个已审计13:87 control最终完整small bank：SHA256 `db7ae6bd1da101ee4b86ef88f5347e5aaae12ea9ea12309234cdcc5b4ad7ed3e`。原始模型seed20261052，训练顺序seed20261109；一组配对，不是独立初始化多seed。
- 只更新既有rank16 q_proj/v_proj LoRA，3686400参数。桥接、Query-Former、投影、残差、MoE、LM base/head全部冻结。没有DOFA在线反传。
- 每臂512次更新/16384条曝光；micro1/accumulation32；fresh AdamW，lr1e-5、weight_decay.01、betas(.9,.999)、eps1e-8、clip1。strict-v1 BF16/eval-with-grad，原始完整答案max256+EOS，不改原prompt/标签/解码/scorer。固定最终checkpoint，每256步保存恢复状态；不按Dev选步数或自动恢复。
- 原11999 CDDM+12000 Plant Train池，每臂2137 CDDM+14247 Plant曝光；植物识别2375，其余Plant任务各2374或2375。逐条顺序等于旧试验control：植物识别按原行均匀有放回采样，其他任务打乱后循环；两臂同样本、同位置，名称频次不进入采样。名称hash仅用于既有诊断切片。
- control CE权重恒1。candidate对Plant task1原权重1.5、其他1；均除以固定全训练流均值 `1+0.5*2375/16384`。实际植物识别约1.40、其他约.93，整体平均为1；不是逐batch或按Dev归一化。原auxiliary项系数.1保持，仅CE加权；不将整个含auxiliary的total乘权重。
- 原始CE、auxiliary、实际CE权重和最终total逐条持久化，报告值必须对应真实backward loss。CPU审计根据冻结records和schedule重算每条权重及 `CE*weight+.1*auxiliary`，检查optimizer计数、冻结指纹、checkpoint、设备和预算。不能只在日志上补权重。

## 资源、重放与封存

GPU5/control UUID `GPU-6277c062-34f6-99c8-c94b-728ea2a63b82`；GPU6/candidate UUID `GPU-fea86bbe-0cbb-b012-7030-805976d5eb9a`。两个独立单GPU worker并行，不是臂内DDP。每卡20GiB allocator，启动空闲至少24000MiB且无其他compute apps，controller及worker CUDA初始化前均预检；不干预其他任务。每worker/controller最多43200秒，总预约86400 GPU秒（24GPUh），并发2。遇失败保留证据、停止peer，零自动重试、额外seed/epoch或下一阶段。

两臂先各自完整重放2283条已消费Development；输出须与历史13:87最终预测逐条完全相同，模型完整指纹、运行控制、输入prompt/视觉hash及strict策略均匹配，两臂联合baseline屏障通过才开始任何训练。不是只比较两张卡互相一致。两臂各生成一次最终2283条，累计9132次生成。联合预算：1024更新、32768训练forward/backward、41900 Stage2 forwards、generation LM forwards最多876672。Train目标长度/forward形状因逐条相同而匹配，实际总生成tokens及运行时间不保证相同，须报告实际消耗。

每臂measurement seal、真实exit receipt以及联合seal完成后才CPU审计和评分。外层watcher保存controller真实退出码。CPU证据审计不是独立GPU重放，也不是未消费数据确认。训练/已消费Dev之外不读取Test/Native标签或预测。

## 固定评价与门槛

原scorer、greedy/min1/max96/batch1及router运行控制保持。明确区分：冻结primary定义为generation任务Token F1、short任务task_correct（此处为严格EM），不能一概称为纯Token F1。主指标用原primary；同时报告原by_dataset/overall中的纯Token F1，及原名称切片。所有评估均不带训练损失权重。

候选须同时满足：植物识别primary较control至少+2pp、且不低于父模型；Plant primary不低于control及父模型；overall primary macro和micro不低于control；任何dataset×task primary相对control及父模型下降均不超过2pp；Plant纯micro Token F1不低于control。CDDM疾病诊断（task5）包含在逐任务保护中。不因某个低频切片或CDDM提升跳过Plant门槛。任何门槛失败则拒绝配方，保留负结果，不继续加步数。

## 文件与验证

新入口 `scripts/agrimoe_plant_species_loss_v1.py`、新配置和测试。复用名称试验的CPU准备、父模型恢复和切片，给原准备函数增加显式protocol参数以保留旧默认合同；共享worker新增新schema分发、实际CE权重和初始化前资源检查；审计重算加权损失及新增保护门槛。旧schema默认损失路径不变。

先运行新损失/梯度、配对schedule、真实持久AdamW训练receipt、权重/预算漂移拒绝、worker启动资源门槛和双卡baseline子进程测试，再回归原采样、串行/并行调度、旧balance和原训练target合同。真实资产CPU预检必须保持0模型调用、CUDA未初始化。完整CI/GPU效果和最终审计不预填。

启动只在代码、注册、控制计划提交并创建PR后执行；启动及最终聚合哈希另记experiment_results，不上传逐样本答案/预测、权重或缓存。不自动merge、晋级、追加训练或声明SOTA。

178项相关CPU测试通过（含新增31项），Ruff、语法和diff检查通过；真实资产CPU_DATA_CONTRACT_PASS，0模型调用、CUDA未初始化。完整CI、GPU效果和最终审计待运行。

启动命令（本worktree根，watcher记录controller真实退出码）：

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 /home/remote/anaconda3/envs/GFM/bin/python -u -m scripts.run_agrimoe_lora_scale_v1 --mode run --config configs/development/agrimoe_plant_species_loss_20261116_gpu56_v1.json --config-sha256 3521abad981de6573f5ce64a6c754091b18c9d7f2a80453942408fec013f8ffb
```

## 实际启动

北京时间2026-11-16 15:13:35启动，watcher PID1118984，controller PID1118986。control worker PID1126475绑定GPU5，candidate worker PID1126478绑定GPU6；两臂完整父模型指纹一致且匹配历史记录，首批真实baseline generation各25/2283已持久化。基线尚未全部seal，0 optimizer更新；这不是完成成绩或效果证明。实际GPU源码commit `a00b39f`、控制commit `c45f10f`，独立PR45：https://github.com/Lucien-Nova/AgriMOE/pull/45 。完整启动/注册/代码/计划/watcher哈希及进度快照见experiment_results对应launch.json。

另在CPU核验全部23999个实际Train对象的source/task类型与冻结records一致，再按完整16384曝光schedule计算实际训练权重，两臂均值为1（浮点误差内），CUDA未初始化、0模型调用。其聚合验证结果及报告SHA记录于launch.json。

## 完成与拒绝结论

实际controller receipt记录完成时间为 `2026-11-16T23:09:11.800052+08:00`（北京时间）；controller耗时约7小时56分钟。两臂及controller均exit0，联合seal和两臂全部measurement seal重新核验，CPU_AUDIT_PASS；registered_checks_pass=false。训练各512更新，联合1024更新/32768训练forward及backward，9132生成请求、41900 Stage2 forwards、226177 generation LM forwards。不是运行中断或审计失败，而是预注册效果和保持门槛未通过。

|指标|父模型|对照CE1|候选CE1.5归一化|
|---|---:|---:|---:|
|植物识别严格EM（192条）|54.17%|51.04%|51.04%|
|Plant primary|59.54%|59.74%|59.86%|
|Plant纯micro Token F1|61.44%|62.26%|62.38%|
|整体primary task宏|64.27%|64.36%|64.33%|
|CDDM疾病诊断Token F1（183条）|77.61%|76.86%|76.52%|

primary继续沿用原定义（generation TokenF1/short task_correct），不能与纯TokenF1混称。候选相对control：Plant primary+0.12pp、纯TokenF1+0.12pp，但植物识别严格EM完全相同且比父模型低3.125pp，未达到+2pp效应或父模型保持门槛；整体primary宏和micro均略降。task protection失败源于植物识别相对父模型超过2pp下降。多词EM两臂均8/46=17.39%，候选低频已见EM3/36，对照4/36，不能以局部TokenF1变化宣称长尾或多词识别恢复。

拒绝此固定配方，保留所有原始产物与聚合证据，不晋级、不自动追加训练或扫权重/LR/seed。与前一轮相结合，已检验的频次采样和任务CE强调均未通过保护门槛；证据不足以将问题唯一定位到视觉编码器、桥接或语言模块。完整分数、门槛、receipt和原audit_report SHA见experiment_results对应result.json。原始QA、预测与权重不提交。
