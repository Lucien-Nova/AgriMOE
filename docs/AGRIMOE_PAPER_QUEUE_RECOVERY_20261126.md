# 固定权重论文队列 v6 恢复

用户于北京时间 2026-11-26 要求在空卡完成剩余实验。v5 于 11-22 00:48 因 test_28 worker 的启动资源检查发现 compute application 失败；test_26/27 同时被控制器中断。v5 保留 37 个完整审计任务（其中 33 个继承、4 个新增），27 个未完成。既有失败目录、预测、receipt 和 seal 均不修改。

本轮 ID 为 `agrimoe_paper_final_20261126_v6`。最佳 25:75 checkpoint SHA256 为 `89b9ed76e4d87aaf0652762f3f7c41fc81236c8629a13abeaabc950b940a6f2e`；原数据、prompt、scorer、min/max new tokens=1/96、batch=1、greedy、固定 64 个 job 均保持。参数更新和 backward 为 0，不新增外部模型生成，不据 Test 选模。

## 恢复与资源

- v6 注册逐 job 绑定 v2/v5 的原始目录和完整 seal 文件集；37 个有效任务保留原始 receipt，不伪装为新模型调用，并重新执行 CPU job audit。
- v5 的 efficiency 继承副本漏掉 `flops_profile.json`。v6 使用 v2 的完整原始 seal 与文件，不修补 v5 原件。
- 资源池沿用已注册 8 UUID，只在无其他 compute application 且空闲 >=24,000 MiB 的卡上启动，allocator 上限 20 GiB，最多 3 并发。
- controller 预检与 worker admission 之间 GPU 可能被其他任务占用。新 worker 在加载模型前最多等待 3,600 秒，保持原空闲检查；仅排除自身 PID，任何其他 PID 均阻止 admission。等待计入本轮 worker-wall 时间；这不重启模型或自动重试失败 job。
- 总累计预算为 400 GPUh。逐 receipt 计入原 baseline 一次、v1 丢弃成本上界 361 秒、v2/v5 全部新执行（包括失败和中断），历史合计 826,847.1507858755 秒，上取整 826,848 秒。本轮余量固定为 613,152 秒。48h/job、14 天 controller、0 automatic retries；发生模型/审计/预算失败时保留证据并停止。
- 最终联合 seal 纳入继承 proof；全部 64 个任务封存后才评分。聚合分别报告继承、新调用和累计预算。

## 验证与交付

`tests/test_paper_campaign_v1.py`、v2、v3、v6 共 76 项 CPU 测试通过；新增文件 Ruff/语法/diff 检查通过。涵盖资源竞争等待、仅自身 PID 豁免、显存不足/UUID/超时拒绝、继承篡改、efficiency 全文件继承和真实子进程控制器接续/不重复计费。

执行命令（工作目录为当前 worktree，由 detached watcher 保存真实 controller 退出码）：

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 /home/remote/anaconda3/envs/GFM/bin/python -u -m scripts.agrimoe_paper_campaign_v6 --mode run --config configs/development/agrimoe_paper_final_20261126_v6.json --config-sha256 27484e8c0970da4aed54f16e57a80b71ec57b32761caa5b99eee8a7a0a40e5d7
```

代码使用独立恢复分支，不自动合并。全部指标及审计结果待队列完成；当前不宣称 SOTA，推理干预仍不替代重训消融、三 seed 和人工评价。

## 实际启动

v6 于北京时间 2026-11-26 11:18:38 启动；watcher PID 2270058、controller PID 2270059，绑定源码提交 `79f4b6f` 和控制计划提交 `638679d`。37 个继承 job 已重新 CPU 审计通过；当前 test_26/27/28 分别使用 GPU0/1/3，worker 均已通过 CLEAN_GPU_ADMITTED。剩余 24 个 job 等待自动调度。当前非最终结果，后续需全量 seal 和 CPU aggregate。独立分支 `fix/paper-clean-gpu-recovery-20261126` 的 GitHub 推送因认证不可用失败，未声称已创建新 PR。
