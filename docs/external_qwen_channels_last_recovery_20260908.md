# 外部模型正式 Test：Qwen 输入修复与队列恢复

日期：2026-09-08。本文只记录外部 Track B 的工程修复，不是 AgriMoE 调参报告。

## 1. 当前任务与冻结模型

| 外部模型 | 正式训练 seeds | 训练状态 | 冻结 checkpoint |
|---|---|---|---|
| Qwen2.5-VL-3B-Instruct | 20260911 / 20260912 / 20260913 | 三次均完成 | 各自 epoch 4 |
| LLaVA-1.5-7B | 20260911 / 20260912 / 20260913 | 三次均完成 | 各自 epoch 4 |

六份训练摘要与十二个 checkpoint 文件已按原训练/执行锁核对。**本轮不重训、不更新参数、不重新选择 checkpoint。**

修复前，三个 Qwen Test 都在保存 **165,975 / 188,743** 条预测后遇到同一输入错误；LLaVA 在原顺序队列中尚未开始正式 r2 Test。

## 2. 故障原因及最小修复

原错误：

```text
ValueError: mean must have 1 elements if it is an iterable, got 3
```

失败请求是第 **165,976** 条（零基位置 165975），AgMMU 的 `question_id=238141`。两张源图顺序为：

1. `238141_2.png`：P 模式、1×1；
2. `238141_1.png`：RGB、312×263。

原 Qwen wrapper 已经逐图做 `convert("RGB").copy()`，因此问题不是“忘记把灰度图转成 RGB”。问题出在 Transformers 的自动通道推断：RGB 转换后是 HWC，但首维 H 为 1 或 3 时可能被误判成 CHW。1×1 会报错，某些高为 3 的图还可能静默处理错误。

唯一推理差异：在独立恢复入口中，用透明 processor 代理显式传入：

```python
input_data_format="channels_last"
```

不改动原 `agrimoe/models/formal_vlm/qwen.py`。以下全部保持原冻结设置：

- 模型和 LoRA 权重、bf16、SDPA；
- RGB 转换方式、原始图像及多图顺序；
- `min_pixels=50176`、`max_pixels=200704`；
- batch size 1、greedy、原答案模式及 4/16/32/96 token 上限；
- 原共享 prompt、参考答案隔离接口、评分器和汇总方式。

**不放大/替换小图，不裁剪，不跳过样本，不改变测试分母。**

## 3. 旧预测为什么允许复用

CPU 审计覆盖全部冻结的 17 个 retained manifest：

| 输入集合 | 请求数 |
|---|---:|
| CDDM | 1,168 |
| PlantExpertVQA | 108,865 |
| EarthVQA | 55,893 |
| AgMMU | 768 |
| AgroMind（13 个 split） | 22,049 |
| **总计** | **188,743** |

审计结论：

- 唯一图像 **37,331** 张，逐个核对源文件哈希、尺寸和模式；
- 全量仅 **1 条请求**存在上述通道歧义，恰为原失败请求；
- 三个已有前缀内受影响请求数均为 **0**；
- 修复格式下已知 resize 几何错误数为 **0**；
- 真实受影响图像的 CPU 预处理产生有限值；
- 6 类普通单图输入以及普通多图输入的新旧 processor 张量完全相同；
- 1×1 故障复现、3×5 静默差异检测、3 组多图顺序检查均通过；
- 三个前缀按 `(dataset, split, question_id)` 和原图顺序逐行核验，均为 165,975 条完整行。

审计文件：[`audit.json`](../outputs/external_qwen_channel_audit_20260908_v1/audit.json)。

这里的兼容性依据是输入格式分支及张量检查，**不是声称在历史硬件/库环境上逐条重放模型得到了位级相同输出**。修复方案与复用资格不根据 Test 答案是否答对或分数高低选择。恢复入口另核对参考答案的源一致性，仅用于保证评分工件未漂移；模型仍只能拿到不含 reference 的 `inference_view`。

## 4. 复用与补跑预算

| GPU | seed | 保留预测 | 新增预测请求 | 最终请求数 |
|---|---:|---:|---:|---:|
| GPU2 | 20260911 | 165,975 | 22,768 | 188,743 |
| GPU3 | 20260912 | 165,975 | 22,768 | 188,743 |
| GPU4 | 20260913 | 165,975 | 22,768 | 188,743 |
| **Qwen 三 seed 合计** | — | **497,925** | **68,304** | **566,229** |

这些是**预测请求数**，不是自回归解码内部 `forward()` 调用次数。CPU 审计/预检模型 forwards 为 0，参数更新为 0。

旧 `outputs/external_track_b_formal_test_r2/qwen/seed_<seed>/` 保持不变；新 Qwen 输出为：

```text
outputs/external_track_b_formal_test_r3/qwen/seed_<seed>/
  execution_identity.json
  predictions.jsonl
  status.json
  formal_test_summary.json  # 只有完整覆盖后才生成
```

旧预测按字节复制，不重新序列化。首次复制及后续恢复均校验前缀字节哈希。遇到残缺行、身份漂移、图序变化或不匹配的执行锁，直接停止，不自动截断/删除/跳行。`r3` 仅标记此次外部评测执行修订，不代表训练了一个新模型。

## 5. LLaVA 队列及资源边界

每卡执行：**Qwen 补跑 → 完整摘要与预测哈希验证 → 原版 LLaVA r2 Test**。

- GPU 与 seed 按原分配固定，并绑定物理 UUID；不会使用 GPU0/1/5/6/7。
- 每个模型启动前等待该卡无其他计算进程，且空闲显存至少 40,000 MiB。
- Qwen 的 PyTorch 分配器上限为 80%；每 25 条检查一次，保留至少 3,072 MiB 空闲显存，若出现其他计算进程则本任务停止。
- LLaVA 保持原 runner 及其运行方式，不套用另一条 W35 路线的 prompt 修补。
- 完整 CPU 预检必须确认 188,743 条共享 prompt（含多图说明）中没有已有的 `<image>` 原生占位符。
- Qwen 子进程失败或没有合法完成工件时，不启动后面的 LLaVA；没有自动重试或自动修改参数。
- 不停止或抢占其他人的任务。

## 6. 冻结身份与复现命令

原正式执行锁：

```text
configs/formal_comparisons/stage2/track_abc_final_execution_lock_r2.json
a22c3d065299f8ccdfe31426c7503934afc22e8e7ae97e80d3cb591da31d33d8
```

本次恢复子锁（同时绑定审计、代码和旧预测哈希）：

```text
configs/formal_comparisons/stage2/external_qwen_channels_last_recovery_v1.json
893469feb7b046fd6cbf224057a79c392f53eeabb3e317d5415480ca2b22e379
```

**已启动的 lane 不要重复启动。** 以下命令用于复现或在核实无同 lane 活动进程后手动恢复：

```bash
cd /home/remote/lichen/code/AgriMoE/AgriMoE
PY=/home/remote/anaconda3/envs/GFM/bin/python
LOCK=configs/formal_comparisons/stage2/external_qwen_channels_last_recovery_v1.json
SHA=893469feb7b046fd6cbf224057a79c392f53eeabb3e317d5415480ca2b22e379
export PYTHONPATH=. HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false

# CPU 全量源数据/前缀/共享 prompt 预检，不做模型推理。
CUDA_VISIBLE_DEVICES='' "$PY" scripts/run_external_qwen_channel_recovery.py \
  --lock "$LOCK" --sha256 "$SHA" --job qwen_20260911 --validate-only

# 每个 seed 对应一个固定 GPU lane；独立 session 避免继承交互终端进程组。
mkdir -p logs/external_qwen_channel_recovery_20260908_v1
export LOCK SHA
CUDA_VISIBLE_DEVICES='' "$PY" - <<'PY'
import os
import subprocess
import sys
from pathlib import Path

for gpu, seed in [(2, 20260911), (3, 20260912), (4, 20260913)]:
    command = [
        sys.executable, "-u", "scripts/run_external_qwen_channel_recovery_lane.py",
        "--lock", os.environ["LOCK"], "--sha256", os.environ["SHA"], "--seed", str(seed),
    ]
    log = Path(f"logs/external_qwen_channel_recovery_20260908_v1/lane_gpu{gpu}.log")
    with log.open("a") as stream:
        process = subprocess.Popen(
            command, stdin=subprocess.DEVNULL, stdout=stream,
            stderr=subprocess.STDOUT, start_new_session=True,
        )
    print(f"GPU{gpu} seed={seed} lane_pid={process.pid}")
PY
```

日常只读查询：

```bash
tail -n 8 logs/external_qwen_channel_recovery_20260908_v1/lane_gpu{2,3,4}.log
cat outputs/external_qwen_channel_recovery_20260908_v1/lane_gpu{2,3,4}_status.json
cat outputs/external_track_b_formal_test_r3/qwen/seed_*/status.json
```

## 7. 验证与状态证据

- 输入审计：通过，`prefix_reuse_compatible=true`；零模型 forwards。
- 回归测试：`tests/test_external_qwen_channel_recovery*.py` 与 `tests/test_external_track_b_test.py`，合计 **46 passed**。
- 新恢复 runner/lane/test：Ruff 检查、格式检查、py_compile 通过。
- 完整 CPU 预检通过：188,743 条源数据/共享 prompt 和 seed 20260911 的 165,975 条完整前缀核验；每条 GPU runner 仍会再次逐行核验自身前缀。
- 首次普通 nohup 启动在终端返回后进程不再存在，未创建恢复输出目录，因此按冻结代码执行顺序尚未构建模型或做推理。具体终止信号未观测；证据保存在 `initial_nohup_attempt_ended.json`，日志没有覆盖。
- 11:38:46（UTC+8）使用 `start_new_session=True` 手动独立会话启动同一冻结配置；三条 lane 的 PID/PGID/SID 均独立，启动记录为 `detached_launch.json`。这不是自动推理失败重试。
- 全量预检与实际跨过报错样本的证据，见 `outputs/external_qwen_channel_recovery_20260908_v1/` 中的独立状态文件；运行日志不是性能结论。

仅当 188,743 条全部保存且正式摘要校验通过，才能标记某 seed 的 Test 完成。不能把“训练完成”“PID 存在”“已有部分预测”当成完整实验结果。外部 Test 分数不用于后续 AgriMoE 的模型选择或优化。

### 已实际跨过原失败样本

2026-09-08 **11:43:39（UTC+8）**，独立只读检查已确认：

| GPU | seed | lane PID | Qwen 推理 PID | 已保存预测（状态快照） |
|---|---:|---:|---:|---:|
| GPU2 | 20260911 | 2498653 | 2498758 | 166,075 / 188,743 |
| GPU3 | 20260912 | 2498654 | 2498754 | 166,075 / 188,743 |
| GPU4 | 20260913 | 2498655 | 2498753 | 166,075 / 188,743 |

三份旧源预测文件 SHA256 均未变；三份新文件的继承字节前缀均与源 SHA256 完全一致。每份新文件的第一个新增请求都为 `238141`，原 `_2.png → _1.png` 图序不变，且新增行已完整落盘。每条任务当时已额外保存 100 条预测，三张卡均有对应的活跃 Qwen 进程。

证据：[`resumed_failure_sample_check.json`](../outputs/external_qwen_channel_recovery_20260908_v1/resumed_failure_sample_check.json)。这是工程恢复成功证据，**不是完整 Test 已完成**；快照时 LLaVA 仍在等待 Qwen 完成。

## 8. 本轮新增文件清单

原冻结训练、模型 wrapper 和正式 r2 runner 文件均未编辑。

| 文件 | 作用 |
|---|---|
| `scripts/external_qwen_channel_recovery.py` | 通道代理与公开输入校验工具 |
| `scripts/audit_external_qwen_channel_recovery.py` | 全量 CPU 输入审计 |
| `scripts/run_external_qwen_channel_recovery.py` | 隔离的 Qwen Test 恢复入口 |
| `scripts/run_external_qwen_channel_recovery_lane.py` | Qwen → 原 LLaVA 的固定 GPU 队列 |
| `tests/test_external_qwen_channel_recovery.py` | 通道推断、真实 processor 及图序测试 |
| `tests/test_external_qwen_channel_recovery_runner.py` | 前缀、断点、输入隔离、GPU 和队列门槛测试 |
| `configs/formal_comparisons/stage2/external_qwen_channels_last_audit_v1.json` | CPU 审计注册锁 |
| `configs/formal_comparisons/stage2/external_qwen_channels_last_recovery_v1.json` | GPU 恢复子锁 |
| `docs/external_qwen_channels_last_recovery_20260908.md` | 本说明及复现命令 |

审计、测试检查、全量预检、启动与恢复证据分别写入前述独立 `outputs/` 和 `logs/` 目录，不覆盖历史实验工件。

## 9. 13:55（UTC+8）资源保护退出后的同锁等待恢复

GPU4于13:32:04、GPU3于13:40:37因其他计算进程进入而触发独占保护，旧lane已终止；不是通道错误复发，也不是全部Test完成。未停止其他进程或降低冻结资源门槛。

- GPU3保留185,175/188,743条完整预测；新等待lane PID2831638。
- GPU4保留184,725/188,743条完整预测；新等待lane PID2831639。
- 两份旧继承前缀仍逐字节一致，末行完整，恢复前整文件SHA已保存。
- 13:55:36实查两新lane均存活，等待PID2792222/2767007释放各自GPU后同锁断点续跑；每卡仍为Qwen完成验证后才衔接LLaVA。
- GPU2原lane2498653及Qwen2498758继续运行，未触碰。

[本次恢复证据](../outputs/external_qwen_channel_recovery_20260908_v1/resource_wait_resume_20260908T055449Z.json)。这是手动恢复等待队列，不是自动推理失败重试；不覆盖已有日志或预测。
