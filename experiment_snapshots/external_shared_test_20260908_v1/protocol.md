# GPU3/4 外部正式 Test 受控共享登记 v1

- 本次仅改变资源调度和独立输出目录；不重训，不改变权重、输入语义、提示、解码、batch=1或评分公式。
- 六个外部正式训练摘要均完成；GPU2原LLaVA seed20260911继续，不触碰。
- GPU3 seed20260912、GPU4 seed20260913：每卡先补齐Qwen已完成行之后的尾部，再在新独立进程中运行LLaVA全188743条。
- Qwen继承r3全部已完成行，SHA/字节数/完整末行/逐条源身份和评分reference完整性均验证；r2/r3只读。保持已登记channels_last修复。
- LLaVA保持原single-image/grid策略，所有adapter只收到无reference视图，完整Test后原评分公式用复合ID副本聚合，原预测不改。
- Test分数不打印、不用于AgriMoE调参或外部模型选择；没有Holdout或新参数更新。
- 共享白名单锁定观察到的PID、启动ticks和完整argv；不停止/暂停其他项目，不停止任何实际模型。只使用pidfd替换自有且暂停后确认无任何child、状态WAITING的旧CPU等待队列；不满足则恢复并拒绝切换。
- PyTorch allocator fraction=0.45（不是总显存硬隔离）；启动要求free>=26000MiB，运行每25预测检查free>=6144MiB。未知GPU进程或显存不足时不启动；运行中则本任务失败退出并保留已完成行，不自动重试。其他项目显存峰值不可保证。
- CPU协调器仅等待资源，不重复已启动任务。每个模型使用独立GPU进程，前一任务进程退出且完整summary身份/SHA通过后才允许后一模型。
- GFM Python用于预检/推理；仅队列handoff使用支持pidfd的系统/usr/bin/python3。
