# 论文测量队列v2：PEFT计时修复与显式基线继承

v1控制器于2026-11-18 00:56:35退出1；完整2283Dev正确图像重放已经seal、真实exit0、CPU审计通过。效率任务在首个warmup生成后检查`All LM calls timed`失败，两个Test worker在加载阶段按停止策略取消，没有产出Test预测。原progress停在旧RUNNING快照，已保留快照并纠正为FAILED。原代码工作区、注册、全部失败、receipt、seal和局部文件均保留。

根因：`PeftModel.generate`委托base LM的generate执行，实际forward可以完全绕过PEFT外层`__call__`。原计时仅挂外层，Requests同时监听base路径，所以发生“实际LM请求有计数、计时events为空”。这不是训练失败或权重变化。新计时同时覆盖外层/base，以调用深度只记录最外有效请求，避免wrapped-forward重复计数；direct-base、wrapped和mixed路径均用真实tiny PEFT/Qwen生成作CPU回归，计时events以测试工厂替代CUDA events，不触碰本轮真实模型参数。

本轮是既有“把所有论文实验跑完”授权内的必要工程恢复；不重跑/覆盖v1，也不把旧automatic_retries=0改成自动重试。新ID`agrimoe_paper_final_20261118_v2`、独立worktree/配置/控制计划与stacked Draft PR，新版本零自动重试。当前最佳25:75权重SHA89b9ed76…、prompt/scorer、188743Test、15Dev条件与392benchmark全部保持；不根据Test换参数或选模。

## 继承、门槛与成本

只继承v1的`dev_correct`，其他失败或中断job不复用。绑定原registration/source-tree、baseline seal/receipt/audit和失败报告SHA；重新核验所有源文件hash及原exit0，再用当前CPU auditor重算身份、输入hash、trace/strict运行策略及全部2283历史输出精确匹配。继承的setup/runtime/private predictions/measurement seal和receipt必须逐字节保持，原receipt的旧config SHA、GPU、PID和elapsed不伪装成新执行。另存`inheritance.json`明确关联当前registration/source SHA，`new_model_requests=0`；联合seal纳入该proof，最终聚合区分继承与新请求。

共223380有效测量请求，其中2283继承，v2新生成221097。原效率失败首个请求无有效seal，另留上界1请求/96LM forwards，不当作有效分数。v1实际worker-wall11205.457秒，其中有效baseline10845.034秒只计一次，其他丢弃工作360.424秒按361秒保守扣减。因此v2运行账本上限从1440000降为1439639秒（含继承baseline原elapsed），累计仍不超过原400GPUh。CPU复核不计GPU用时。

v2先将有效baseline继承并封存，然后只启动efficiency。效率全部392请求及真实计时/重复一致性通过封存审计后，才释放其余Test与Dev条件，避免计时故障再次白白取消Test加载。其他资源不变：注册8UUID池、只用clean卡/20GiB/startfree24000MiB、最多3worker、48h/job/14dayscontroller；不干预其他进程，失败立即终止自身peer并把progress写为FAILED/active={}。

结果指标和论文身份/缺失项沿用`docs/AGRIMOE_PAPER_FINAL_20261117.md`，不会把推理干预当重训消融/三seed或人工评价。所有旧失败保留在PR46；新恢复不自动合并、不扩大数据、不继续训练或声称SOTA。

## 修改文件

`scripts/agrimoe_paper_campaign_v1.py`修复通用计时、终态、协议化身份/预算，增加显式继承/效率门控；旧schema无继承时保留原流程。新`scripts/agrimoe_paper_campaign_v2.py`固定源证据、恢复ID及预算，复制/复核有效baseline。聚合入口只在显式继承时接受原receipt，通过当前proof验证后记录继承和丢弃成本，原评分器不变。新增`tests/test_paper_campaign_v2.py`覆盖真实PEFT调用、嵌套计数、继承篡改/不伪造退出、预算、真实子进程效率门和失败终态。

158项相关CPU测试通过（62项队列/恢复核心及96项回归），Ruff/语法/diff通过。真实源baseline重算CPU审计通过，2283请求原封存/receipt/历史输出/输入和trace一致，0新模型请求、CUDA未初始化。完整CI、真实v2效率测量和最终全量审计待执行。

启动命令（本worktree根，由本地watcher保存controller真实退出码）：

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 /home/remote/anaconda3/envs/GFM/bin/python -u -m scripts.agrimoe_paper_campaign_v2 --mode run --config configs/development/agrimoe_paper_final_20261118_v2.json --config-sha256 0f19ca48839dda35cf159088a9b4bd1803e9813da2c56ec71161c92c40e95e66
```

## 实际恢复启动

v2于北京时间2026-11-18 01:37:17启动，watcher PID3073550/controller PID3073552，GPU源码commit573dc4d/控制commit965f0ad。PR47：https://github.com/Lucien-Nova/AgriMOE/pull/47 。原baseline2283条继承并重新CPU审计通过，原receipt保持不变。实际efficiency worker PID3075282在GPU1，已观察307/392条真实生成及计时，profiler warmup已完成，没有failure记录；不是只存在PID或CPU检查。本次快照非最终效率分数；后续Test/probe待效率job封存审计通过自动释放。source/config/plan/watcher/proof哈希及快照见experiment_results对应launch.json。

效率中的三次输出一致性由最终全量聚合再次检查；前置job门检查完整计时、真实请求、冻结状态/输入及封存。latency口径为cached-features输入下的model.generate，包含Stage2/prefix/LM，排除数据物化/CPUcollator/原图编码；不能冒称原图到答案的完整应用耗时。

## 效率门已通过，Test已接续

北京时间2026-11-18 02:22核验efficiency392/392完成、真实exit0及JOB_EVIDENCE_AUDIT_PASS，通过9372次generation LM forwards。队列自动启动test_00/01/02，分别GPU1/3/4，PID3330455/3330493/3330521，目前加载模型/数据中，尚无完整Test分数。共2/64完成（含继承baseline）、3active/59pending，无failure记录。效率原receipt/seal/audit及当前状态快照见experiment_results对应efficiency_pass.json；该CPU证据审计不是完整队列或独立GPU重放完成。
