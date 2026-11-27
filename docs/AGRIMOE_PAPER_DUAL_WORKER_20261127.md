# 固定权重评测 v9：每卡两个登记 worker

用户于2026-11-27明确要求每张空卡挂两个worker，并要求快速启动。保留固定checkpoint、prompt/scorer、数据、greedy1/96和batch1，0参数更新；只更改推理调度与资源准入。不据Test选模，不重跑已完成的48个任务。

- v8在代码与82项CPU测试通过后正常SIGTERM停止，48个审计产物保留；未完成分片留档，恢复消耗计入预算。没有跨控制器交接、SIGSTOP或等待旧PID的逻辑。
- v9是新注册/新输出，独立分支。每卡最多2个worker，最多5卡/10worker。GPU仍使用原8UUID池；allocator每worker20GiB，准入空闲>=24000MiB。
- 只允许本轮登记的存活PID及匹配/proc start ticks的进程同卡；外部compute PID、PID复用、第三个本轮worker、低显存和错误UUID均拒绝。registry绑定注册SHA，worker持controller lease，admission快照纳入新worker测量seal并在CPU审计复核。
- 已完成48个job直接继承原seal/receipt/audit及原inheritance proof，后者另存source_inheritance.json。剩余16个job共56318请求。v8切换新增worker-wall为4170.44018352218秒，向上取整扣除；v9余499326秒，累计仍<=1440000秒。并行同卡时按各worker墙钟之和保守记账。
- 资源等待3600秒、48h/job、14天controller，0自动重试。全部测量封存后才评分，效率基准保持先前独占GPU的原始结果，不冒称双worker延迟为独占性能。

82项CPU测试通过，包括同卡双worker、未知PID/复用PID/第三worker/显存和UUID拒绝、资源等待与封存admission、三张卡各两个真实子进程的完整控制循环、来源凭据及继承proof篡改拒绝。新代码Ruff及语法检查通过。

代码文件：scripts/agrimoe_paper_campaign_v1.py、scripts/agrimoe_paper_campaign_v3.py、scripts/agrimoe_paper_campaign_v9.py、scripts/aggregate_agrimoe_paper_campaign_v1.py、tests/test_paper_campaign_v9.py；注册configs/development/agrimoe_paper_final_20261127_v9.json。最终评分与效果尚未产生。

## 实际启动

v9于北京时间2026-11-27 11:01:14启动，watcher/controller PID3311311/3311312，源码01050b5、控制计划c211762。48个job继承复审通过，GPU1/3/4/6/7各2个worker，共10个活跃、6个待调度；10个worker均CAMPAIGN_GPU_ADMITTED，正在加载模型/数据，当前无failure文件。物理GPU2属于其他用户任务，未占用。启动记录见experiment_results对应v9_launch.json。GitHub推送因认证缺失失败，代码/注册/记录已本地提交，未声称已更新PR。
