# PR #34失败后的阶段证据修复（v2，未启动GPU）

v1在完成control训练和生成后，因`Historical LoRA control predictions differ`停止。
其预测、训练reports/receipts及runtime尚在worker内存，无法恢复输出差异条数或完整目标审计。
保存的bank已证明LoRA权重本身也不同；根因尚未确定。
本修复解决异常前证据持久化缺口，并补充可复现性观测，不声称已经修复GPU数值重放。

## 修改范围与兼容性

新增独立`scripts/train_agrimoe_content_replay_sft_v2.py`，从v1链路派生，
复用原训练函数、采样、优化器、原标签/EOS、prompt/scorer、预算和精确重放门槛。
独立`scripts/agrimoe_replay_evidence_v2.py`实现不可覆盖的阶段证据、校验和差异摘要。
v1源码/注册/失败报告/输出均保留，不修改历史hash，不为旧输出补写伪造的测量seal。

v2注册：`configs/development/agrimoe_content_replay_sft_20261104_v2.json`。
`execution_enabled=false`、`approved_by_user=false`；validate/preflight可用，
run/worker/audit入口拒绝执行，不继承已失败v1的GPU权限。
本PR只修复和CPU验证；没有新GPU forward、训练、评分、重试、Test/Native或模型晋级。

## 先持久化，再检查

每个已完成阶段单独写入`outputs/<v2>/stages/<阶段>/`，使用exclusive创建、
文件flush/fsync、目录fsync和阶段seal；重跑同目录或修改已封存文件会被拒绝。
阶段如下：

1. setup：references、两臂plans、完整初始指纹、起点bank和执行环境摘要，先于初始指纹断言。
2. baseline_generation：完整预测、输入证据、累计request trace、生成前后模型/controls/执行摘要，
   先于冻结检查和历史baseline精确比较。
3. control_training：原计划、实际reports/receipts、bank+optimizer states、累计trace、
   更新前完整性/执行摘要和更新后controls，先于训练后完整性检查。
4. control_generation：与baseline同样的证据，先于冻结检查和control重放比较。
5. candidate_training和candidate_generation：相同保存规则；只有control精确重放通过才会进入。

阶段保存覆盖的是已完成并返回的训练/生成阶段。进程在训练函数内部异常、被强杀或硬件故障时，
尚未返回的内存内容仍不能保证保存；不将阶段保存冒充逐step checkpoint/resume。
中途未写完的stage没有有效seal，不能作为完成证据。

control比较同时计算输出和bank差异，先写`control_replay_diagnostics.json`再抛出异常：
包括行数/身份是否匹配、不同输出条数、不同权重张量/元素数、绝对/L2差和finite/topology。
不把原文、逐项标签或参数值写入公开摘要。身份或结构不匹配时用null/false表示不可比，
不截断zip后伪装成完整比较；不使用容差放宽`predictions_exact && weights_exact`要求。

成功路径仍需14项原测量证据，另增加差异摘要和`stages_manifest.json`，共16项联合测量seal。
CPU auditor验证全部stage seal/manifest，核对阶段预测、计划、reports/receipts、bank及optimizer
moments与最终证据完全一致后，再进行原训练审计和评分。
失败stage证据本身不代表成功exit或`CPU_AUDIT_PASS`。

## 执行环境观测

记录CPU/CUDA RNG状态SHA256、Torch/CUDA/cuDNN版本、线程数、TF32与SDP后端设置、
确定性算法/警告模式、cuDNN deterministic/benchmark和CUBLAS workspace配置。
只读状态、不启用或更改确定性设置，不消费随机数，不初始化未启用的CUDA context。
环境变量仅允许识别的CUBLAS值，其他值写`UNRECOGNIZED`，不收集任意环境或凭证。

这些记录支持后续比较，不证明CUDA/BF16非确定性就是唯一原因。
v1没有这些完整记录，无法倒推出当时全部执行状态；不能声称已解释历史所有差异。
下一次GPU诊断应另注册有限预算，先检查训练重放，再考虑运行新配比候选。

## 验证

108项相关CPU测试通过，其中新增24项，覆盖：

- 真实worker控制流程（CPU模拟模型/forward边界）中基线不一致、生成完整性失败、
  训练完整性失败、control重放失败，确认阶段证据已落盘且candidate不执行；
- 成功路径完成六阶段和最终seal；阶段篡改、缺失、重复写入、路径逃逸拒绝；
- 同时保留预测与权重差异、identity/长度/dtype/shape/nonfinite/零范数边界，输出无NaN；
- optimizer moment变化不能通过阶段/最终checkpoint精确比较；
- 快照不改变RNG/确定性状态、不初始化CUDA，未知环境值不输出；
- 默认关闭注册在实际main分派前拒绝run/worker/audit；原v1训练、采样、目标和冻结回归。

CPU模拟验证的是生产worker的控制流与证据保存顺序，不冒充完整模型或GPU训练重放。
Ruff/py_compile/diff检查通过；完整CI和真实GPU重放尚未核验。
真实资产CPU预检状态另见本次工程验证摘要。

复现相关测试：

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /home/remote/anaconda3/envs/GFM/bin/python -m pytest -q tests/test_content_replay_sft_v2.py tests/test_replay_evidence_v2.py tests/test_content_replay_sft_v1.py tests/test_content_replay_plan_v1.py tests/test_training_targets_v1.py tests/test_arm_integrity_v1.py
```

真实CPU资产预检通过：23999 Train/2283 Development/两臂各128批，历史对照封存证据核验通过。
工程检查摘要：`experiment_results/agrimoe_content_replay_evidence_v2_20261104_cpu.json`。
源码tree SHA256：`800cc11688be4edd17d57697efe40026baba56e70b390d9a7fc9aa898eff5c22`。
默认关闭注册SHA256：`f05d16c0e2bbe662e8ba68ae452ce03e8dae9e26215e9d855099e7c96dab37b0`。
