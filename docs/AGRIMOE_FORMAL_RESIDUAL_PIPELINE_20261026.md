# 全量 direct residual：worker / receipt / seal / Development 链路

## 当前状态

- 原提交：`3fed51c`；历史 v1 注册、历史结果与 `outputs/...v1/launch_audit.json` 不改写。
- 新草案：`configs/formal_comparisons/stage3/agrimoe_direct_residual_full_20261026_v2.json`。
- 2026-10-26 用户明确授权启动三 seed，并要求运行至固定工作量完成、无墙钟上限、提交 PR。
- v2 注册现为 **execution_enabled=true、approved_by_user=true**；`wall_time_unlimited=true`，墙钟时限为 null。
- 工作量仍固定；每卡 20 GiB 上限、24,000 MiB 启动余量、三并发、零自动重试，禁止追加 seed/epoch。
- 新控制计划为 `../autoresearch/plans/agrimoe_direct_residual_formal_full_20261026_v2.json`；不重开旧 campaign。
- 本次完成的是源码链路和合成 CPU 测试，**不是三 GPU 实训完成**，没有真实 2,283 条 Development 指标。
- 旧四行 linear-MSE smoke 不验证真实 AgriMoE 全量训练，不作为本轮 parent 或成功 receipt。

## 草案科学合同（执行前须审阅）

三个固定 seed 分别为 20261052/53/54，设备沿用草案登记的 GPU4/6/7 UUID；不能在 worker 内换卡。
每个 seed 都从同一固定 parent 分别恢复 control/candidate，fresh AdamW。
两臂都训练 bridge+LoRA，候选另外训练零初始化 direct cached-visual residual。
共享 LR=1e-5，residual LR=1e-3；weight decay=.01，clip=1；不是参数量/FLOPs 匹配。

所有 23,999 Train 行都使用原始答案 CE。旧 semantic 原型仍仅来自固定 Train64 的两来源各 8 个实体；
全量 Train 中满足既有 `entity_record` 规则且在固定词表内的行使用 CE+.1*alignment，其余行 CE-only。
这是一项明确的新全量扩展策略，不宣称与旧 Train64 实验完全相同；不从 Dev 标签构造训练目标。
固定最终 checkpoint，不按 Dev 选 checkpoint/seed。

每臂四个 epoch，每个 epoch 独立 Python seeded shuffle：

| 项目 | 每臂 | 每 seed 两臂合计 |
|---|---:|---:|
| Train 曝光 / backward / teacher LM forward | 95,996 | 191,992 |
| optimizer update | 752 | 1,504 |
| 每个 epoch | 187×128 + 63 | 同左 |

尾批 loss 除以真实 63，不补样本，不跨 epoch 合并。三 seed 总计 4,512 updates、575,976 backward。
用户本轮明确批准 **无墙钟时间上限**：launcher 使用 `wait(timeout=None)`，但固定工作量不变。
这不授权无限追训或重试；失败仍停止并留档，不继承已关闭 campaign。

Development 是固定 cache 的 `calibration` 分区，2,283 行，历史已消费，不是独立确认。
每 seed 生成 parent-correct 及两臂 correct/zero/wrong 共 7 组（15,981 请求）；
Stage2 总计 207,973 forwards；generation LM forward 上限 1,534,176。
wrong donor 按相同来源、task、不同 pair 的最小 sample_id 固定，选择过程不读取答案。
生成使用 label-blind collator；不把 semantic 实体标签作为推理输入。

## 证据顺序

1. launcher 检查授权、源码已提交/工作区、源码树 SHA、config SHA、设备与显存余量；新建唯一 trial 目录。
2. 写入 config 原始字节和 provenance（Git commit、trial、源码/config SHA）；向 worker 继承 FD/inode lease。
3. worker 验证 lease、UUID、20 GiB allocator cap、数据 hash 与 Train/Calibration 边界；真实运行训练和预测。
4. 写入初始/最终小参数库、optimizer states、实际 targets/semantic/visual/loss receipts、请求 trace、runtime。
5. 所有原始产物联合 `measurement_seal.json` 后退出；worker 不评分、不写 launcher 成功状态。
6. launcher 根据真实子进程退出、超时和 seal 写 `completion_receipt.json`，固定 seal/provenance hash。
   非零退出/超时/无 seal 保存 failure，禁止自动重试或覆盖。
7. CPU auditor 从固定资产重建原始 token/EOS、shuffle、semantic 原型、references、donor 与视觉 receipt；
   检查连续 optimizer step、实际 LR 分组、冻结小参数库、loss 公式、计数和 seal/receipt。
   这是 receipts/小参数库审计，不是独立完整 GPU 权重重放。
8. 三个 seed **全部**审计通过后，才按既有 `grouped_metrics` 评分。
   汇总保留每个 seed/条件、跨 seed mean/sample std，不选择最佳 seed，不自动晋级、不宣称 SOTA。
   汇总会剔除 `per_sample`；逐行预测、references、权重与 receipts 仅留在 ignored outputs。

## 当前可执行的 CPU 命令

从源码仓库根目录执行：

```bash
CUDA_VISIBLE_DEVICES='' PYTHONPATH=. /home/remote/anaconda3/envs/GFM/bin/python \
  -m scripts.train_agrimoe_direct_residual_formal_v1 --mode validate \
  --config configs/formal_comparisons/stage3/agrimoe_direct_residual_full_20261026_v2.json

CUDA_VISIBLE_DEVICES='' PYTHONPATH=. /home/remote/anaconda3/envs/GFM/bin/python \
  -m pytest -q tests/test_formal_direct_residual_v1.py tests/test_direct_visual_residual_v4.py \
  tests/test_training_targets_v1.py tests/test_mean_residual_requests_v1.py \
  tests/test_expanded_contract_v1.py tests/test_expanded_contract_v2.py tests/test_arm_integrity_v1.py \
  tests/test_decoder_lora_v3.py tests/test_grounded_lora_v1.py tests/test_visual_semantic_alignment_v2.py \
  tests/test_cached_visual_prefix_residual_v1.py
```

当前授权版本相关回归结果：**86 passed**（含正式链路 16 项），14 条既有依赖弃用 warning；耗时 178.79 秒。
真实 cache/parent CPU 预检通过：23999 Train、2283 Development、2283 observable donors；未加载模型。
新增文件 Ruff、相关文件 py_compile、git diff --check 通过；未运行完整 CI 或真实 GPU worker。

合成测试覆盖尾批、真实 CPU AdamW/targets/semantic loss、证据篡改、launcher 成功/失败/超时/缺 seal、
缺 seed 阻止评分，以及合成 2,283 行×三 seed 汇总。它们不是真实实验指标，也不替代完整 CI。

## 真实运行产物齐备后的 CPU 汇总命令

以下命令仅在三 seed 真实产物齐备后通过；缺任意 seed、seal 或成功 receipt 时拒绝。
不应创建占位 receipt 来使其通过。

```bash
CUDA_VISIBLE_DEVICES='' PYTHONPATH=. /home/remote/anaconda3/envs/GFM/bin/python \
  -m scripts.aggregate_agrimoe_direct_residual_formal_v1 \
  --config configs/formal_comparisons/stage3/agrimoe_direct_residual_full_20261026_v2.json \
  --runs outputs/agrimoe_direct_residual_formal_full_20261026_v2 \
  --output outputs/agrimoe_direct_residual_formal_full_20261026_v2/development_summary.json
```

执行 GPU 前核对新控制计划与本轮授权，提交并冻结源码/config/资产 hash；
三 seed 独立 launcher，超时仅在显式配置有限时限时启用。
本轮按新授权提交/推送源码并创建 Draft PR，之后启动 GPU；不自动合并、不安装依赖、不访问 Test/Native。
运行进度只记录在本地 `progress.json` 和 run.log（阶段/计数/步数，不含答案）。
