# LoRA 双臂断点迁移到 GPU0/1

用户要求：两组在各自下一个完整断点后一起迁入 GPU0–4 内的空卡。选定 GPU0/control、GPU1/candidate；这是当前 25:75 对照实验的工程迁移，不增加科学因素、有效训练轮数或新 seed。

## 冻结的运行合同

- 原注册保持逐字节不变：`configs/development/agrimoe_lora_dataset_balance_20261108_gpu56_v2.json`，SHA256 `1b135f1551f490d81348cd22372d0da98f287fc2528c9568d4a6c160ee8de152`。
- 迁移注册：`configs/development/agrimoe_lora_balance25_migration_20261108_gpu01_v1.json`，SHA256 `e1570274dbcf293d3aaca7e3ec1d58f4571941686ff088d0c81e031d0df590b5`。
- 原源码 SHA256 `3e616bbeeee03ef858b6435a73a686628fdcc8f948d071ec07bd99de6b4b62b6`；迁移源码 commit `0c3b201`，源码 SHA256 `93e8ce0c82f98d3473c95bff68362b0c8d9e8e0318d361137665c57c15ea7d71`。
- 原工作区 `/home/remote/lichen/code/AgriMoE/.worktrees/lora-dataset-balance25-20261108` 的源码不修改。
- 迁移工作区 `/home/remote/lichen/code/AgriMoE/.worktrees/lora-checkpoint-migration-20261108`，使用独立分支和 stacked PR。
- control：GPU5 → GPU0，在 update1024 / exposure32768 恢复。
- candidate：GPU6 → GPU1，在 update1536 / exposure49152 恢复。
- GPU0 UUID `GPU-cda6fe81-63da-c256-362d-226bd355b6e1`；GPU1 UUID `GPU-abd59f3c-32e3-aeca-8b87-94720edc5d25`。
- 两组都到断点、完成退出并核对证据后，才在新设备一起启动。等待上限3小时；仍执行原启动时间起算的36小时/臂、36小时/controller及72GPU小时保守总上限，不重置时钟。仅2个GPU worker并发，每个allocator上限20GiB，启动空闲至少24000MiB且无compute app。
- 原始采样、数据池、学习率、损失、每臂2875次有效更新/91999次曝光、最终checkpoint选择、2283条已消费Development、prompt/scorer/greedy min1/max96及七项性能门槛全部不变。
- 复用两组各自已有的独立基线和原baseline barrier，不重新生成基线。
- 不读取Test/Native，不增加seed/epoch，不自动重试或后续实验，不晋级、不合并。

## 迁移过程与证据

新CPU supervisor检查源进程PID/start_ticks/cmdline hash及原源码hash，暂停旧supervisor的轮询，避免一次有意中断触发对端终止。分别等待预注册的checkpoint/sidecar，向对应源worker发送SIGINT。源worker已有的Requests异常出口保存完整请求列表及可能正在执行的请求；不依赖未安装的热迁移工具。

旧supervisor随后恢复并接收终止信号，正常回收它自己的worker、写入中断/失败receipt并释放lease。旧运行不会被伪装为成功完成；这些中断证据与迁移注册关联，迁移完成后的联合审计另存于新工作区。

迁移器只复制与断点SHA严格匹配的report/target前缀及已完成基线、此前所有周期checkpoint。完整原始尾部和中断trace留在源目录，迁移handoff保存它们的hash。源信号可能发生在下一次micro计算中，因此每臂最多丢弃并重放32次曝光/forward/backward、1次已完成optimizer更新，合计额外上界64次micro、2次update；这部分计算单独记录，不隐藏在有效5750次更新/183998次曝光中。超界即停止，不自动重启。

恢复时先核对bank白名单、shape/dtype/finite及冻结bank不变，再加载AdamW所有动量、step与param-group超参数。累计更新器从已保存的逐参数计数继续，不重置optimizer。最后恢复Python、NumPy、CPU/CUDA RNG与数据位置，记录实际bank/AdamW/RNG精确相等证据后继续训练。

每次新增更新仍fsync记录，周期checkpoint继续按原step编号保存。已有baseline请求前缀、保留的训练请求、恢复后的剩余训练及最终生成合成完整trace，正常seal后运行原完整CPU审计，并额外审核迁移链接、原始尾部、前缀和恢复标记。原科学注册仍绑定原设备；审计只有在迁移注册及seal核对成功时才接受新设备UUID。

## 验证与限制

124项相关CPU测试通过：真实随机损失下连续训练与恢复训练的权重/AdamW/逐步loss逐字节一致，包含一直无梯度的参数；拒绝错误step、数据位置、前缀、bank和optimizer；真实子进程验证断点后中断、无断点超时恢复旧supervisor、新GPU UUID环境绑定、完成receipt及失败停止对端；迁移审计拒绝源证据/前缀/trace/恢复标记/seal篡改。Ruff、py_compile和diff检查通过；完整CI未验证。

CPU一致性测试不是实际GPU轨迹重放证明。跨卡数值策略仍为strict-v1，恢复状态核对后才训练；不宣称跨卡最终权重已独立复现。迁移前的allocator峰值没有单独持久化，原worker代码强制20GiB上限；恢复后的峰值另行记录。实际迁移/最终指标以live_processes、resume_state、completion_receipt和audit_summary为准，注册完成不等于已经完成换卡。

## 命令

在迁移工作区中，CPU预检（不发信号、不执行模型）：

```bash
CUDA_VISIBLE_DEVICES='' /home/remote/anaconda3/envs/GFM/bin/python -m scripts.run_agrimoe_lora_migration_v1 \
  --mode check \
  --config configs/development/agrimoe_lora_dataset_balance_20261108_gpu56_v2.json \
  --config-sha256 1b135f1551f490d81348cd22372d0da98f287fc2528c9568d4a6c160ee8de152 \
  --migration configs/development/agrimoe_lora_balance25_migration_20261108_gpu01_v1.json \
  --migration-sha256 e1570274dbcf293d3aaca7e3ec1d58f4571941686ff088d0c81e031d0df590b5
```

实际后台迁移使用同一组参数，`--mode run`。该命令只启动一次；不要复制执行造成重复操作。新运行目录是迁移工作区内的 `outputs/agrimoe_lora_dataset_balance_20261108_gpu56_v2`；同名目录分别属于两个不同工作区，原注册不改名。

## 实际完成

2026-11-09T01:46:53+08:00两组在GPU0/1实际恢复，bank/AdamW/RNG精确相等校验通过；最终均退出0。2026-11-09T12:27:56+08:00联合CPU_AUDIT_PASS，25:75的7/7科学门槛均通过。候选/对照最后100步平均loss分别为0.67337819/0.67183159。源中断证据保留；control在途1次micro、candidate在途最多2次micro，均无额外已完成optimizer更新。

重复control的完整指标、reports/最终预测哈希、LoRA/完整最终模型指纹与PR40精确一致。相同seed重放不能当作新seed独立确认；候选仍无独立GPU轨迹重放证据。完整结果见 `experiment_results/agrimoe_lora_dataset_balance_20261108_gpu56_v2_result.json`，CPU审计源SHA256 `8a3d94fc1666943bc2019e2fb1843b725fda34e785eda3b5664d8a307ffce6c1`。不自动合并、晋级或启动后续实验。
