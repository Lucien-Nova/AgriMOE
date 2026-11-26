# 论文评测五卡并行交接

2026-11-26 用户明确要求使用另外两张空卡并估算完成时间。GPU4/5 无 compute application；GPU6/7 虽利用率低仍有其他用户进程，不使用。总并发从3增至5，原400GPUh累计预算不扩大，模型和测量合同不变。

新工作区与运行 `agrimoe_paper_final_20261126_v7` 保留原 v6 worker 的源码路径与进行中的生成。v6 dispatcher 在 sleep 边界 SIGSTOP，三个 worker test_26/27/29 保持运行，其 PID/start ticks/原开始时间固定到新注册；v7 只安排未启动 job。已有38个成功任务精确保留，原3个任务均 exit0 后才终止并唤醒旧 dispatcher，让它记录实际 exit code/elapsed。原始 interrupted_receipt 即使退出码为0仍保持原文；v7另存 source_receipt，派生 receipt 明确标记来源，不能伪称新执行。若源 worker 失败或 PID 被复用则停止，不重试。

源 dispatcher 的停止是主动调度交接，原 run 最终 FAILED 不代表这3个已交接 worker 推理失败。新总 seal 与 CPU auditor覆盖所有测量、继承 proof、来源凭据；38个已完成 worker 成本只计一次，源活跃 worker和新 worker成本计入剩余610018秒，累计不超过1440000秒。旧 v6 source/config/结果不覆盖，不修改运行中源码。

CPU验证：68项队列/交接测试通过，含真实子进程退出码、PID复用拒绝、TERM先于CONT，以及1个源worker+4个新worker并发上限串联。独立分支，不自动合并；remote认证缺失时只报告本地提交。

当前是固定权重推理评测、0更新，不是新增训练；预计GPU生成时间使用实测按数据集分层速度计算，AgMMU/AgroMind无同运行实测时使用保守假设并明确不确定性；CPU完整评分耗时另计。

## 实际启动与时间估算

v7 watcher/controller PID2970742/2970743，源调度器 PID2270059 已暂停，源 test_26/27 保持生成；test_29已exit0，保留待父进程记录receipt，GPU3立即接续。新worker dev_random_router/test_30/test_31分别GPU3/4/5，全部CLEAN_GPU_ADMITTED。当前38个任务已完成审计、5个活跃、1个原任务待交接凭据、20个待调度，无失败文件。源码6c31b87、控制计划e66e9db。

按已测每条耗时：Plant约6.66秒、Earth约0.70秒、Dev按来源约3.22/4.93秒；剩余AgMMU/AgroMind无本轮实测，以3/6/10秒场景估算。剩余约70GPUh的中间场景，五卡理想14小时，固定队列/尾部与每job300秒加载后约18小时；慢尾场景约26小时。因此GPU生成估计北京时间11月27日07:00–15:00，CPU完整评分/审计另计。并非确定承诺。

GitHub推送再次因认证不可用失败，新代码和启动记录已在独立本地分支提交，尚无新PR。
