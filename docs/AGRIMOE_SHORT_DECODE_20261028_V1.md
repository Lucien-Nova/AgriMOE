# 零更新短答案解码对照（Draft PR）

## 本PR范围与隔离

唯一因素：固定 candidate checkpoint 上的 `min_new_tokens=2` versus `1`。
不改模型参数、prompt、scorer、最大生成长度或样本，不运行 SFT/DPO/GRPO。
本PR新增独立入口/测试/注册，既有桥接、生成、训练及scorer源文件均不改。
最初关闭态草案已在2026-10-29获用户明确批准，资源见下。
在独立 Git worktree 中开发/执行；`--asset-root` 指向原项目，只读固定资产。
结果写入**执行工作区自身**的全新 `outputs/agrimoe_short_decode_20261028_v1`，
不覆盖正式训练目录、历史score、GPU4失败证据或GPU5重跑产物。

## 固定资产与样本

- 同时保留两个已完成candidate：seed20261053、seed20261054，均通过原CPU审计。
  不按Dev分数挑选较好的seed，不等待GPU5结果来改变本对照样本或合同。
- 注册绑定原运行config、checkpoint及审计报告SHA；原seal/receipt完整校验后才允许加载。
- 原cache `calibration` 分区全部**2283条**、原顺序，不按答案长短/正确率选择子集。
  其中CDDM1126、PlantExpertVQA1157；这是历史已消费Development，不是新独立确认。
- 输入仍使用原label-blind collator；真实答案不进入模型batch。
- 每个checkpoint内先完整重放min2；必须与原`candidate_correct`逐行字符串精确一致，
  否则该checkpoint的min1被阻断。环境/恢复漂移不能解释成解码收益。
- 两臂均micro-batch1、greedy、max_new_tokens96，相同RNG seed、样本、可观测输入和prompt hash。
- min1对整个原cohort统一使用，不利用参考答案、类别候选或是否单token来决定推理参数。

## 有限预算与执行开关

| 项目 | 整轮 |
|---|---:|
| checkpoint数 | 2 |
| 解码条件数 | 2 |
| generation / Stage2 requests | 9132 |
| generation LM forward上限 | 876672 |
| optimizer updates / backwards | 0 / 0 |
| GPU并发 | 1 |
| 自动重试 | 0 |

2026-10-29用户明确批准：**GPU6，最多24小时（86400秒），20GiB显存上限，
启动空闲至少24000MiB**；固定9132生成请求、单并发、零更新、零自动重试。
GPU UUID：`GPU-fea86bbe-0cbb-b012-7030-805976d5eb9a`。
执行注册现为`execution_enabled=true、approved_by_user=true`；source/config/控制计划SHA重新冻结并提交。
这是一项新的明确授权，不继承旧三seed训练的无墙钟上限政策。
缺授权、资源、固定资产、重放一致性或冻结检查即停止；不自动换设备/追跑/进入下一阶段。

## 证据、评分与结果解释

- 请求钩子逐条验证每个Stage2调用和LM forward；禁止teacher/training request。
- checkpoint加载前恢复各自seed的RNG，并核对历史完整初始化指纹，提前阻断恢复差异。
- checkpoint加载不允许setup forward；候选小参数库按原拓扑/shape/dtype/finite精确恢复。
- 参数全部冻结，no_grad生成；每臂前后完整state fingerprint、梯度状态和运行控制不变。
- raw predictions/references、prompt identity、trace、runtime联合seal，worker本身不评分。
- launcher按实际子进程退出码、超时和seal生成completion receipt；失败保留、不重试。
- CPU audit先校验seal/receipt、原资产、重放、prompt与预算，再调用原`grouped_metrics`。
- 主报告保留两个seed、全部原任务和来源；重点报告PlantExpert原short子集的task-correct，
  同时检查CDDM各任务、generation F1及空输出变化。`short`划分来自原输入合同，不按gold长度重分。
- 首词与yes/no参考一致但多答的计数只是post-seal诊断，**不把它们改判为正式正确答案**。
- 固定描述性检查：两个seed的Plant short是否都提升、CDDM任一task是否下降超过.02、空输出是否增加。
  这些不是SOTA/正式晋级门槛，不自动选择解码方案，也不触发训练。
- 汇总不包含逐样本预测/参考答案；CPU receipts/fingerprint审计不是完整独立GPU重放。

## 分阶段后续（不在本PR自动执行）

1. 先完成本零更新解码对照，区分EOS下限冲突和真实内容错误。
2. 若仍有输出合同问题，另开定向短答案SFT PR，仅使用Train监督、含EOS，并混入长答案/CDDM replay。
   不能将健康评估的全部长参考强行改成单词；输出类型必须由推理可观测规则确定，不从Dev gold推导。
3. SFT不足时才另注册DPO或GRPO；正确性优先，不能奖励“错误但短”，不能使用Dev错题答案训练。
   每阶段单独注册资源、固定对照与失败标准，禁止自动循环。

## CPU复现命令

在本PR工作区根目录执行；本机资产目录为 `/home/remote/lichen/code/AgriMoE/AgriMoE`：

```bash
PY=/home/remote/anaconda3/envs/GFM/bin/python
CONFIG=configs/development/agrimoe_short_decode_20261028_v1.json
ASSETS=/home/remote/lichen/code/AgriMoE/AgriMoE
CUDA_VISIBLE_DEVICES='' "$PY" -m scripts.compare_agrimoe_short_decode_v1 --mode validate --config "$CONFIG"
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. "$PY" \
  -m pytest -q tests/test_short_decode_v1.py tests/test_formal_direct_residual_v1.py
SHA=$(sha256sum "$CONFIG" | cut -d' ' -f1)
CUDA_VISIBLE_DEVICES='' "$PY" -m scripts.compare_agrimoe_short_decode_v1 \
  --mode preflight --config "$CONFIG" --config-sha256 "$SHA" --asset-root "$ASSETS"
```

GPU入口（仅按上述已提交注册执行，不得重复启动/覆盖）：同模块 `--mode run --config ... --config-sha256 ...
--asset-root ... --authorize-gpu-uuid ...`。完成后以`CUDA_VISIBLE_DEVICES=''`执行`--mode audit`，
所有预测和权重留本地ignored outputs，Git只保存经审查的源码、注册及聚合结果。

## 本次PR验证

- 129项相关CPU测试通过，其中新增解码对照测试43项；14条既有依赖弃用warning，耗时20.26秒。
- 两个真实candidate checkpoint的原seal/receipt、CPU audit及完整2283条数据身份预检通过。
- 新文件Ruff、py_compile通过；未运行真实GPU生成、完整CI或任何SFT/DPO/GRPO。
- 控制计划为原控制仓库的`plans/agrimoe_short_decode_20261028_v1.json`，本轮批准后登记到运行列表；
  GPU5原计划及源码不改。该控制仓库不向其上游推送。

## 2026-10-29执行授权更新

本轮在隔离工作区更新授权并增加加载时RNG/初始化指纹检查；不改GPU5源码。
真实GPU结果仍须运行完成、seal/receipt及CPU审计后才成立，不自动进入SFT/DPO/GRPO。

本轮执行前验证：131项相关CPU测试通过（其中解码对照45项，14条既有warning，19.24秒）；
真实固定资产和完整2283条cohort再次CPU预检通过。新增初始化指纹漂移会在任何生成前被拒绝。
