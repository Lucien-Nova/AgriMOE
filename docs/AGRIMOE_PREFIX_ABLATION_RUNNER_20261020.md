# 冻结父模型的视觉前缀消融 runner

## 当前状态

本 PR 为独立诊断工具实现，不是模型性能改进或 SOTA 结果。入口为
`scripts/diagnose_agrimoe_prefix_ablation_v1.py`，注册草案为
`configs/development/agrimoe_prefix_probe_20261020_v1.json`。

**执行保持关闭**：`execution_enabled=false`、`approved_by_user=false`、源码树哈希为空。
上述为默认模板的初始状态；用户随后批准首轮预算并允许选择低占用 GPU，
本次另建 GPU4 执行注册，不把默认模板或旧 v3 授权改写成已运行。
本轮只使用合成 CPU 数据测试；未加载真实缓存/模型、未运行 GPU、未生成真实指标。
真实 GPU、显存占用、既有模型加载与数据集集成尚待获授权后的试运行验证。

这是下一步定位视觉贡献所需的受限入口，不提供自动扫参、扩大训练或模型晋级功能。
训练策略/架构候选须另行注册，并在有限 campaign 内追踪预算与结果。

## 固定实验合同

- 仅复用 v3 已冻结的四条 Train 身份、共同父模型、两组同源配对与原 crop-token CE。
  输入绑定逐项等于哈希固定的 v3 注册；**不继承 v3 的运行授权**。
- 单个冻结父模型、eval、全部参数冻结、no-grad、BF16、原 token 合同与 source 配对。
- 条件：correct、correct replay、zero visual、wrong visual、no prefix。
  最后一项使用 correct 输入，仅去除前缀；MoE/decoder 视觉通路可能仍在，不能称纯文本模型。
- 每个条件 4 次 Stage2 样本 forward、8 次 teacher-forced LM 样本 forward。
  总计 **20/40**，更新、backward、训练曝光与生成均为 **0**。
- 每个条件的真实模块调用顺序固定为 `(Stage2, LM, LM) × 4`；micro-batch 固定为 1。
  forward pre-hook 会在多余调用、缓存/生成式调用、grad-enabled 调用执行前拒绝。
- 模型加载/设置阶段的 `nn.Module` forward 被全局临时 hook 禁止，防止遗漏初始化推理；
  hook 在离开该阶段时清除。构造和权重初始化不是模型 forward，但全部计入 wall time。
- 同时核对旧测量路径计数与真实模块 hook 计数，不只相信同一计数器。
- 每个矩阵单元（含非对角项）重放必须满足 `|replay-reference| ≤ 1e-5+1e-5×|reference|`。
- 封存后还须复现 v3 父模型的 correct/zero/wrong 聚合 CE：
  4.075058102607727、3.832772582769394、3.88283209502697，使用同一容差。
  不一致则保留封存记录、停止，不事后调容差或选择其他初始化。

固定状态检查包含完整 persistent `state_dict` 的前后运行时指纹、模式、MoE config/噪声、
参数 requires-grad、梯度为空及前缀状态恢复。非 persistent 内部状态不属于该指纹证明范围。
该 Train 机制诊断不替代固定 Development evaluator 或官方/独立确认评测。

## 批准和预算边界

真正运行须同时满足：
1. 用户明确确认 campaign 的资源与数据范围；不能由自动继续消息代替。
2. 新 trial 与 campaign 启用并批准；trial 绑定注册 SHA，campaign 明确列出 trial ID。
3. workflow 的 `approved_run_plans` 明确包含新 trial，不自动沿用 v2/v3。
4. 审查并提交目标与控制仓库源码/注册，冻结源码树 SHA；运行时记录两个 commit 及计划哈希。
5. CLI 提供准确配置 SHA 与 GPU UUID，预检和真实设备 UUID 均匹配。

本入口接受用户已批准的首轮固定上限；设备从 campaign 的已批准 UUID 集合中选择，
每次试验在注册与 CLI 中固定 UUID，不允许运行中换卡。本次选 GPU4
`GPU-a680361b-b871-e0f3-0e03-2e317749d1b6`。PyTorch 分配器上限 20 GiB，
启动前至少空闲 24,000 MiB，单 worker 1,800 秒、零自动重试，不干预其他进程。
分配器上限不是整个 CUDA 进程/驱动上下文的物理显存硬限制，实际须另报告并复核。

统一预算目录为本地 `outputs/agrimoe_campaign_budget_research_campaign_20261020_v1/`。
每次启动**保守预约完整 1,800 秒，不退款**；失败也占用一个槽位。最多 8 次、总预约不超过
14,400 秒。该诊断同样消耗一个槽位，不因为没有参数更新而免费。
后续同 campaign 的 runner 必须复用这个账本，不得换目录补充预算。
进程锁 FD 传给 worker，因此父进程意外结束时，存活 worker 仍持有并发锁。
实际超时/中断仅终止 launcher 自己创建的进程组；不按 nvidia-smi 的外部 PID 发信号。
若 wall time 超出预约，记录 overrun 并停止该 campaign，而非把超时写成预算内成功。
这不是操作系统权限沙箱或硬实时保证；账本/批准文件不得人工改写以规避限额。

## 封存与独立 CPU 审计

worker 先写 registration、provenance、原始矩阵、操作计数、forward trace 和运行时冻结记录，
建立哈希 seal 后才调用汇总函数。结果只描述 NLL 差异，始终不晋级/不宣称独立确认/SOTA。
逐对矩阵和日志留在本地；Git/PR 只保存经审查的源码、注册、汇总和哈希。

审计位于 `scripts/audit_agrimoe_prefix_ablation_v1.py`。它不导入 worker 的汇总函数，
也不读取 `.pt`、重新评分数据集或执行 GPU；它从已封存的数字独立重算均值、差值和重放，
验证 60 条调用事件、预算、预约与完成回执、allocator 记录和运行时冻结证明的一致性。
报告明确标记 `gpu_replayed=false`、`full_weights_independently_verified=false`。
它不能单凭日志证明 GPU 真正执行过，也不构成独立的全模型权重重放验证。
任何 failure、篡改、超预算或重复输出都会拒绝；完成审计只创建一次，不覆盖历史审计。

## 本轮可安全运行的命令

在目标项目根目录，仅校验注册元数据，不接触绑定的数据/权重，不导入 Torch：

```bash
CUDA_VISIBLE_DEVICES='' /home/remote/anaconda3/envs/GFM/bin/python \
 -m scripts.diagnose_agrimoe_prefix_ablation_v1 \
 --mode validate --config configs/development/agrimoe_prefix_probe_20261020_v1.json
```

相关 CPU 回归：

```bash
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
 /home/remote/anaconda3/envs/GFM/bin/python -m pytest -q \
 tests/test_diagnose_agrimoe_prefix_ablation_v1.py \
 tests/test_agrimoe_visual_condition_probe_v1.py \
 tests/test_r2s_vision_boundaries.py \
 tests/test_diagnose_agrimoe_update_stability_v1.py
```

结果：**124 项通过**（新 runner 测试 51 项），Ruff 检查通过。
包括全部依赖与 CUDA API 均被模拟的 CPU worker→封存→独立审计串联测试；其中的数字与
“成功”回执仅为合成夹具，不能作为真实模型、显存或 GPU 实验成功的证据。

真正运行须先审批、冻结，再根据批准后的配置 SHA materialize `--mode run` 命令；
当前草案不能执行。`--mode worker` 是 launcher 内部入口，不能手工绕过监控启动。
实际运行完成后，清空 CUDA 可见性，再以同一配置与准确 SHA 执行 `--mode audit`。
本轮没有执行 run、真实 worker 或真实资产 audit。

## 隔离回归与子进程环境

新文件叠加到 Git 源码临时副本后的可移植回归：**4,544 项通过、6 项原有跳过、
52 项历史审计明确分层**，85.09 秒，退出 0。附加 Python 文件打开检查记录到原服务器
研究目录访问尝试为 0；它不是操作系统/子进程沙箱，也不代表全套历史审计通过。
这次使用现有 GFM 环境，不是重新安装依赖的验证。

该完整隔离检查早于最后的子进程环境隔离补充：launcher 现在强制 worker 离线并禁用
HF 遥测，从子进程环境副本移除 GitHub/OpenAI/HF API 凭证，不修改父进程缓存或变量。
补充已纳入相关测试；最新提交的远端结果须单独核验，不能把早期结果当作新 head 全通过。

## 用户后续授权与设备选择

用户明确批准上一轮资源/数据范围，并允许在其他 GPU 上选择低占用设备，提示当前 GPU4。
只读查询中 GPU4 空闲约 44,995 MiB、利用率 0%，比 GPU0（利用率 68%）更适合。
实际启动前仍须重新查询，不能把一次快照当长期空闲保证。

协议不再把物理 GPU0 写死：资源 UUID 必须格式正确、在 campaign 批准集合内，且启动
参数、CUDA 可见性、真实设备和运行时审计全部一致。全局 4 小时/8 次预约账本不随设备
变化而重置。新增相关回归后，相关 CPU 测试 **126 项通过**。

默认模板 `agrimoe_prefix_probe_20261020_v1.json` 保持关闭。实际执行注册使用独立 ID
`agrimoe_prefix_probe_20261020_gpu4_v1`，在源码提交后冻结源树与配置哈希。
本节记录授权和准备，不是运行完成或模型性能证明；真实结果另保存审核后的摘要。
