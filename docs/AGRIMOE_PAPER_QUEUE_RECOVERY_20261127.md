# 论文测量队列 v8：单控制器恢复

2026-11-27 用户要求继续完成所有剩余任务。v7 于 2026-11-26 17:19 退出；失败是 `Source controller did not close handoff`。旧调度器在退出期限内未完成关闭，导致 v7 停止其他 worker。旧 v6/v7 的日志、注册、receipt、seal、失败和中断预测完整保留，不修改或重启原运行。

## 固定科学合同

- 继续使用固定最佳 25:75 checkpoint SHA256 `89b9ed76e4d87aaf0652762f3f7c41fc81236c8629a13abeaabc950b940a6f2e`。
- 同一原始 64 job 账本，188743 Test、15×2283 Dev 和392效率测量；prompt/scorer/数据/greedy min/max new tokens=1/96、batch=1不变。
- 0参数更新、0 backward、0新外部模型生成；不因Test换参数/权重，不宣称SOTA。
- 新实验 `agrimoe_paper_final_20261127_v8`，独立输出和分支，保留每次失败，0 automatic retries。

## 恢复范围与凭据

v7 的45个已审计 job 按原 seal 完整复制，原 receipt 保持逐字节不变。另有 v6 的 test_26/27/29 全部已封存，原 `interrupted_receipt.json` 的实际 exit_code 均为0；这些原始凭据完整保存。v8独立CPU审计其测量，另写显式标记 `DERIVED_FROM_ORIGINAL_EXIT0_RECEIPT` 的 receipt，将 seal/config/PID补充绑定到冻结的 v6/v7原注册；不把它伪装为新执行。配置固定所有文件SHA，原始凭据仍可直接复核。

共48个完整任务可继承，新生成仅16个缺失 job、56318请求：dev_fixed_pair、dev_swap01、test_36/37/38、dev_feature_noise、test_39/40/41、dev_feature_mask、test_42–47。原中断 job 的部分预测不当成完整有效结果，消耗仍计入预算。

v8复用已有 v3 单控制器执行循环；全部继承在 CPU 完成后，所有新worker均由同一个控制器直接启动和wait/reap。没有 SIGSTOP/SIGCONT、旧进程PID监视或源控制器退出回调，也不调用 v7 live handoff。

## 资源、账本、停止条件

沿用已批准8UUID池，最多5并行，只在无其他compute application且空闲>=24000MiB的卡上启动，allocator上限20GiB。资源竞争时在模型加载前最多等待3600秒，任何其他PID均阻止admission；不干预其他用户进程。48h/job、14天controller，资源等待和加载均计入worker-wall。

400GPUh（1440000秒）原累计预算不扩张。计入原baseline一次、v1丢弃成本上界361秒、v2/v5/v6/v7全部真实新执行的成功/失败/中断receipt；继承副本不重复计费。历史合计936502.2444927776秒，按936503秒保守扣除，v8可用503497秒（约139.86GPUh）。原v6中已退出worker等待交接期间的elapsed也全额保守计入，不退款。

任何模型、身份、输入、source hash、receipt/seal、审计、资源等待超时或预算违规均停止该注册并留证，不自动重跑。全部64个job封存后才做最终评分，另存测量seal和CPU审计/汇总，不覆盖外部模型历史成绩。

## 验证

81项相关CPU测试通过：v1/v2/v3/v7/v8；新增代码Ruff/语法/diff检查通过。覆盖原凭据和派生凭据篡改、非零实际退出拒绝、预算/文件/来源/新增未完成job拒绝、无live依赖、真实子进程单控制器继承与只启动缺失job、原耗时不重复扣减。

启动前逐一CPU复审48个历史job（包括3个待交接job），模型新调用0，CUDA不初始化。最终指标和全量审计仍待真实队列完成。GitHub认证缺失时仅保留本地独立分支，不能声称PR已创建或更新。

## 实际启动

v8 于北京时间2026-11-27 10:37:17启动，watcher/controller PID3149860/3149987，源码提交5e97fb9、控制计划89c30a8。48个历史job（含3个原exit0待交接job）已全部CPU复审通过，0新增模型调用、CUDA未初始化；正式run中又完成继承复核，随后开始3个新worker。当前GPU1 dev_fixed_pair/PID3165797，GPU3 dev_swap01/PID3166130，GPU4 test_36/PID3166170，均CLEAN_GPU_ADMITTED。进度48/64完成、3活跃、13待调度，无failure文件；模型/数据加载与后续推理仍在进行，尚非最终结果。只有空卡可用才扩展到5并行，不占用其他compute进程所在GPU。

GitHub推送因认证不可用失败；代码与注册均提交到独立本地分支fix/paper-single-controller-20261127，未声称已更新PR。

本轮变更文件：scripts/agrimoe_paper_campaign_v1.py、scripts/agrimoe_paper_campaign_v3.py、scripts/agrimoe_paper_campaign_v8.py、scripts/aggregate_agrimoe_paper_campaign_v1.py、tests/test_paper_campaign_v8.py、configs/development/agrimoe_paper_final_20261127_v8.json、本说明和experiment_results中的v8启动摘要。
