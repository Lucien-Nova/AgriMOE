# AgriMoE E2：epoch1 adaptation warmup 隔离开发诊断

日期：2026-10-10（Asia/Shanghai）。依据：`AGRIMOE_TRAIN_DEV_TUNING_PLAN_20261008.md` E2，以及 `scripts/run_agrimoe_track_b.py` 的实际源码 API。

## 1. 本次交付与明确未做事项

仅交付/补强以下隔离文件，未修改正式 runner、冻结配置、权重、数据或既有输出：

- `scripts/tune_agrimoe_adaptation_warmup_dev.py`
- `tests/test_tune_agrimoe_adaptation_warmup_dev.py`
- 本文档。

**没有执行 pilot，也没有结果或正式改善声明。** 本次未运行模型 forward/backward、真实 optimizer step、GPU 查询、GPU 进程管理、训练或评分。单元测试只用合成 CPU fixtures；用于 role-update 审计的 step 也是注入的 synthetic step，而不是 AdamW 真训练。

未读取任何正式 Test predictions/references 或当前 400 确认 references，亦未计算它们的 hash。未触及主 agent 的 GPU2 Dense 确认迁移文件。没有另选模型或启动其他模型服务。

### parent existence：已核实，但不等于完成 lineage 验证

只读 `stat` 已确认以下正式 seed20260911 epoch1 文件存在：

```text
outputs/stage3_agrimoe_track_b_formal_v1/seed_20260911/checkpoint_epoch_01.pt
size: 37,212,325 bytes
```

本次未加载或散列这个真实 checkpoint。CLI 每次都先检查它存在且不是 symlink，**先于注册配置读取/hash**。不存在则抛出 `FileNotFoundError`，提示 fail closed、待注册新 fit 计划。没有 Stage1/W35/epoch4/重新初始化替代 parent，也不会自动补训 epoch1。

真实运行/CPU validate 时还必须通过获批的 checkpoint SHA、parent run config、epoch1 trainer history、tensor topology/shape/dtype/finite 校验；仅文件存在并不证明这些检查已通过。

## 2. 单因素、预算与 optimizer 身份

| 项目 | control | warmup8 |
|---|---|---|
| parent | 同一正式 epoch1 参数 | 同一正式 epoch1 参数 |
| seed / Train 顺序 | 20260911 / formal epoch=1（第二 epoch）顺序前 4096 条 | 完全相同 |
| optimizer 起点 | fresh AdamW，空 state | fresh AdamW，空 state |
| bridge LR | 1e-5，固定 | 1e-5，固定 |
| LoRA LR | 第一步直接 1e-5 | 前 8 步乘 `min(local_update / 8, 1)` |
| MoE LR | 第一步直接 1e-4 | 前 8 步乘同一 ramp |
| updates / exposures | 32 / 4096 | 32 / 4096 |
| micro / accumulation | 4 / 32 | 4 / 32 |
| calibration | 同一分层 256 条，最终评一次 | 同一分层 256 条，最终评一次 |

两臂合计 64 updates、8192 Train exposures；这不是 8192 个独立训练样本。每臂 1024 micro-batches，无额外 smoke optimizer update、无 checkpoint 搜索、无校准中途选模、无动态扩大预算。

正式 `_save_checkpoint` 只保存 `trainable_model`、`next_epoch`、`trainer_state`，**没有 optimizer moments**。这里恢复的是模型参数，不是正式 AdamW state。注册值必须是 `fresh_adamw_both_arms_no_moment_restore`；拒绝声称 moment restore 的配置。AdamW 固定 `betas=(0.9, 0.999)`、`eps=1e-8`、`weight_decay=0.01`，统一 global clip=1.0。

每臂构建模型前重设同一 seed，再精确加载相同 parent trainable tensors。保持原视觉/语言接口、objective、MoE 配置、generation padding 和 decoder 不变，没有引入开发 repair。

Router 使用正式 continuation 位置 `(188 + local_update - 1) / 751`，即前向进度 188/751 至 219/751；不是重新压缩成 32-update schedule。LoRA/MoE 第 8 步达到满 LR，第 8–32 步与对照 LR 相同。

## 3. 数据防火墙与名单预注册

输入路径不是 CLI 任意路径：`FILES` 内固定正式 Train/calibration cache、audit、parent、vocabulary、query/MoE config 与源码 API。每项都必须在注册配置中提供 SHA256，且禁止 symlink。Qwen 原始 3B 的实际两个 safetensors shards、index、tokenizer/config 运行文件也逐一校验；index 只能引用已登记 shards。配置本身必须通过外部 `--config-sha256`。

cache 固定为：

```text
outputs/stage3_agrimoe_track_b_formal_v1/train_calibration_cache.pt
sha256: 675806c5ba923e91d1fb2f17034a6ffaf31d6f9e61a942c8ac8cc20be51dd9ef
```

这个值来自已存在的 Train/calibration audit，不是 Test/确认 reference hash。脚本不跟随 audit 中的 manifest、annotation、Stage1 等路径。audit 中 calibration 的历史 Development 路径虽然含 `manifests_retained`，这里仅使用固定、已审计 cache 的 `calibration` 数据；**不加载 retained split，不打开这些历史 manifest，更不打开 Retained Test/reference**。

加载 cache 后要求键集合恰为 `format_version/provenance/train/calibration`，23999 Train / 2283 calibration，provenance 与 pinned audit 完全一致、`sealed_test_used=false`。额外 Test/retained split、重复身份、跨 split 身份重叠、未知 dataset/task 或禁止 split 标识一律拒绝。

- Train：复用正式 `_split_by_dataset` 与 `balanced_interleave(seed=20260911, epoch=1)`，取前 4096 条。
- calibration：按 dataset×task 建桶、桶内 sample ID 排序，等分层 round robin 取 256 条，最后按 dataset×task×ID 排序。短桶耗尽则跳过，不重复抽样。必须覆盖全部现有 strata。
- 注册配置预先存放**有序**的 4096 / 256 个 `SHA256(sample_id UTF-8)`；不 hash 问题、答案或 references。运行前重算并逐项比较，禁止临时换名单。
- 在 CUDA 初始化前原子创建全新输出目录，写入注册预算、两份有序 ID hash 列表与 lineage；既有目录、失败目录、symlink 目录都不复用。失败不会自动 retry/resume/清理输出。

默认 `--mode validate`：只做文件 SHA、CPU checkpoint/schema 与 cache/名单校验，不构建模型、不做 forward、不查询/启动 GPU、不创建输出目录。它会读取允许的真实 checkpoint/cache，因此**本次只运行合成 tests，没有执行这个真实 validate**。

## 4. GPU 独占与显式启动条件

`run` 必须同时满足：

1. 注册 `resource.gpu_uuid`、CLI `--gpu-uuid`、额外 `--authorize-gpu-uuid` 及 `CUDA_VISIBLE_DEVICES` 都是同一个完整物理 `GPU-...` UUID，不接受物理 index 或 MIG。
2. UUID 映射必须可核实；允许任一已经授权且当前无其他计算任务的物理卡。GPU2 的 Dense 确认有优先级，不能与其并发运行。
3. GPU 模式可为 `Default` 或 `Exclusive_Process`；启动前无 compute PID、memory.used≤64 MiB（允许显示上下文）、utilization=0。每步复查进程所有权，不改变硬件模式。
4. 持有 UUID 专属 `/tmp/agrimoe-warmup-dev-GPU-....lock` 非阻塞 flock；不 unlink 锁 inode。协作锁与每步进程所有权检查同时要求；不声称 Default 模式提供硬件级独占保证。
5. PyTorch 只见一个 CUDA 设备，BF16 可用，设备 UUID 可核实。各臂/各 update 及 calibration 前只读检查 compute PID，最多允许当前 runner PID。

脚本只通过带 timeout 的 `nvidia-smi --query-*` 查询；不 kill、迁移、暂停其他任务，不 reset GPU，也**不自动改变 compute mode**。模式/资源准备由协调者在另行授权下处理。硬件模式不满足或环境无法可靠报告 UUID/PID 时，不绕过检查。

`run` 设置 `HF_HUB_OFFLINE=1` / `TRANSFORMERS_OFFLINE=1`，只读本地 Qwen；不增加下载、网络调用或 telemetry。

## 5. 梯度/真实更新审计与诊断指标

每个 optimizer update 前：

- Train scalar loss finite；accumulation denominator 固定 32。
- bridge/LoRA/MoE 每个 role 必须有 finite、非零聚合 gradient，记录 gradient tensor 数、active/registered tensor 数、preclip role norm。
- global clip 返回 norm 必须 finite，postclip gradients 再做 finite 检查。

每个 update 后：

- 实际参数有限，逐 role 比较 step 前后参数，记录 update norm、parameter norm、update/parameter ratio、changed tensor 数；聚合零更新或非有限更新直接失败。
- AdamW state 中的 tensor 全部 finite。
- `control/updates.json`、`warmup8/updates.json` 逐步保留累计 exposures、LR、loss、clip 和 role 审计。role 是正式 runner 的 bridge/lora/moe 三类；不是逐专家或逐参数“全部必须非零”的更强声明。

最后固定 calibration 每臂只评一次：使用原 `TaskBatchSampler`、greedy `generate(max_new_tokens=96, min_new_tokens=2)` 和原 `answer_token_f1`。仅保存分层计数、macro dataset-task token F1、language loss 等汇总；不写 raw references/predictions，也不调用会输出 raw reference 文件的 `trainer.evaluate()`。

输出包含：

- 根目录 `registration.json`、`lineage.json`；
- 各臂 `optimizer_start_audit.json`、`updates.json`、`summary.json`、最终 `checkpoint_pilot.pt`；
- 成功时 `comparison.json`；失败时 `failure.json`（仅 error type，不序列化可能含样本文本的异常消息）。

固定窗口报告 first8 / last24 / all32 clip frequency，以及 first8 最大 unclipped global gradient。诊断 gate：warmup8 first8 最大 norm 不超过 control，calibration macro F1 相对下降不超过 0.01；满足 gate 且 F1 增益≥0.01 才值得另行预注册后续实验。即使通过，`formal_improvement_claim=false`。没有独立确认授权前，不得用当前 400 或 Test 来选择方案/背书结果。

## 6. 注册配置 schema 与待执行命令

**本次没有创建或注册新的 JSON 配置，也没有 launch。** 下面只供后续协调者授权 CPU 注册和 GPU 运行后使用；不能把示例路径或 placeholder 当作已存在文件/已批准 hash。

注册必须是全新 `configs/development/*.json`，不能含 Test/retained/confirm/reference/prediction/holdout/400 名称。输出必须是 `outputs/agrimoe_warmup_dev_*` 的全新直接子目录。schema 的字段集合严格锁定：

```text
schema_version = 1
experiment = track_b_epoch1_adaptation_warmup
seed = 20260911
parent_policy = formal_seed20260911_epoch1_parameters
optimizer_policy = fresh_adamw_both_arms_no_moment_restore
allowed_splits = [train, calibration]
sealed_test_used = false
retained_used = false
budget = runner.BUDGET (全部字段，不允许增减)
input_sha256 = {runner.FILES 的每个 key: 实测并获批的 SHA256}
qwen_sha256 = {runner.QWEN_FILES 的每个 basename: 实测并获批的 SHA256}
train_id_sha256 = 4096 个有序 sample_id hash
calibration_id_sha256 = 256 个有序 sample_id hash
output_dir = 全新输出目录绝对路径
resource = {
  gpu_uuid: 协调者授权完整 UUID,
  exclusive_authorized: true,
  owner_pid_policy: this_process_only,
  hardware_compute_mode: Default
}
acceptance = {
  max_calibration_f1_drop: 0.01,
  continue_f1_gain: 0.01,
  gradient_window_updates: 8
}
```

受检 `FILES` 还包括 fork/formal runner、objective、bridge、router、semantic、mmap/cache、data ordering、calibration sampler 和 F1 metric 的实际源码；runner 修改后必须重新注册 hash，不能用旧配置。

### CPU 注册候选生成（本次未执行）

下面生成候选配置到 stdout，不训练、不初始化 CUDA，不创建 outputs。**需要先获得允许读取 Train/calibration cache 和获批 parent SHA 的注册授权；本轮不要执行。** 输出须人工 review 后另行封存到新注册文件。不要读取任何确认/Test references 来补名单或 hash。

```python
# 后续授权环境中运行；不是本次已执行步骤。
import json
import os
from pathlib import Path
from agrimoe.data.mmap_cache import load_private_mmap_cache
from scripts import tune_agrimoe_adaptation_warmup_dev as r

checkpoint = r.ROOT / r.FILES["checkpoint"]
if not checkpoint.is_file() or checkpoint.resolve() != checkpoint:
    raise FileNotFoundError("epoch1 missing: register a new fit plan")
# 由协调者先批准真实 parent 身份；不能填虚构 SHA 或另一 parent。
# 先排除所有固定输入/model-file symlink，再散列；绝不跟随到禁止数据。
fixed_inputs = [r.ROOT / path for path in r.FILES.values()]
model_inputs = [r.ROOT.parent / "models/Qwen2.5-3B-Instruct" / name for name in r.QWEN_FILES]
if any(path.resolve() != path or not path.is_file() for path in fixed_inputs + model_inputs):
    raise ValueError("missing input or symlink: fail closed before hashing")
approved_parent_sha = r.checked_sha(os.environ["AGRIMOE_APPROVED_EPOCH1_SHA256"])
if r.digest(checkpoint) != approved_parent_sha:
    raise ValueError("approved epoch1 SHA mismatch")
uuid = os.environ["AGRIMOE_WARMUP_GPU_UUID"]
output = r.new_output(Path(os.environ["AGRIMOE_WARMUP_OUTPUT"]))
config = {
    "schema_version": 1,
    "experiment": "track_b_epoch1_adaptation_warmup",
    "seed": r.SEED,
    "parent_policy": "formal_seed20260911_epoch1_parameters",
    "optimizer_policy": "fresh_adamw_both_arms_no_moment_restore",
    "allowed_splits": ["train", "calibration"],
    "sealed_test_used": False,
    "retained_used": False,
    "budget": dict(r.BUDGET),
    "input_sha256": {key: r.digest(r.ROOT / path) for key, path in r.FILES.items()},
    "qwen_sha256": {
        name: r.digest(r.ROOT.parent / "models/Qwen2.5-3B-Instruct" / name)
        for name in sorted(r.QWEN_FILES)
    },
    "train_id_sha256": [],
    "calibration_id_sha256": [],
    "output_dir": str(output),
    "resource": {
        "gpu_uuid": uuid, "exclusive_authorized": True,
        "owner_pid_policy": "this_process_only", "hardware_compute_mode": "Default",
    },
    "acceptance": {
        "max_calibration_f1_drop": 0.01, "continue_f1_gain": 0.01, "gradient_window_updates": 8,
    },
}
paths, audit = r.checked_inputs(config)
r.load_epoch1(paths["checkpoint"])
cache = load_private_mmap_cache(paths["cache"])
if cache.get("provenance") != audit["provenance"]:
    raise ValueError("cache/audit mismatch")
train, calibration = r.select_data(cache)
config["train_id_sha256"] = [r.id_digest(s) for s in train]
config["calibration_id_sha256"] = [r.id_digest(s) for s in calibration]
r.validate_registration(config, output, uuid)
print(json.dumps(config, ensure_ascii=False, indent=2, allow_nan=False))
```

### 默认 CPU validate（本次未执行）

所有变量由协调者提供，尤其 config SHA 必须来自封存注册，不从禁止文件获得。项目解释器为已存在的 `../.venvs/agrichat/bin/python`。

```bash
cd /home/remote/lichen/code/AgriMoE/AgriMoE
: "${AGRIMOE_WARMUP_CONFIG:?已封存的新注册 JSON 绝对路径}"
: "${AGRIMOE_WARMUP_CONFIG_SHA256:?已批准的配置 SHA256}"
: "${AGRIMOE_WARMUP_OUTPUT:?已注册的全新输出绝对路径}"
: "${AGRIMOE_WARMUP_GPU_UUID:?已授权的完整物理 GPU UUID}"
PYTHONDONTWRITEBYTECODE=1 ../.venvs/agrichat/bin/python -m scripts.tune_agrimoe_adaptation_warmup_dev \
  --config "$AGRIMOE_WARMUP_CONFIG" --config-sha256 "$AGRIMOE_WARMUP_CONFIG_SHA256" \
  --output-dir "$AGRIMOE_WARMUP_OUTPUT" --gpu-uuid "$AGRIMOE_WARMUP_GPU_UUID"
```

未传 `--mode` 等同 `--mode validate`，此命令不检查 GPU 当前状态。

### 显式 GPU pilot（禁止在本次执行）

协调者确认硬件独占/空闲、完成新注册并另行授权 launch 后，才执行同一配置的：

```bash
CUDA_VISIBLE_DEVICES="$AGRIMOE_WARMUP_GPU_UUID" PYTHONDONTWRITEBYTECODE=1 \
  ../.venvs/agrichat/bin/python -m scripts.tune_agrimoe_adaptation_warmup_dev \
  --mode run --config "$AGRIMOE_WARMUP_CONFIG" \
  --config-sha256 "$AGRIMOE_WARMUP_CONFIG_SHA256" \
  --output-dir "$AGRIMOE_WARMUP_OUTPUT" --gpu-uuid "$AGRIMOE_WARMUP_GPU_UUID" \
  --authorize-gpu-uuid "$AGRIMOE_WARMUP_GPU_UUID"
```

没有 `--max-steps`、`--resume-checkpoint`、`--moe-warmup`、任意 LR 或任意 parent 路径 API。

## 7. Tests、API 核对与 runtime 未验证边界

源码已核对：

- 正式 `build_model(args, vocabulary, device)`、`_parameter_groups`、`_set_phase`；
- checkpoint 的 `next_epoch=1` 是零基 next-epoch，history/global updates 必须为 epoch1/188；
- `VisionLanguageCollator` / `VisionLanguageBatch.to(device)`、`objective_aligned_loss`；
- `set_training_progress`、`TaskBatchSampler`、`generate` 和 `answer_token_f1`。

检查方式只限合成 fixtures、AST 和针对这两个 fork 文件的 lint。没有调用正式训练/评估 main。测试覆盖：预算/身份 schema、两臂参数一致及空 optimizer state、warmup LR、固定名单/分层/重叠拒绝、parent 缺失优先、config SHA、拓扑/dtype/finite、梯度及更新 finite/零值审计、GPU UUID/独占/保护设备与 mock 只读查询、默认不 launch、不写输出、诊断不冒称正式结果。

项目测试命令（临时输出在 `/tmp`，不写仓库 pytest/bytecode cache）：

```bash
PYTHONDONTWRITEBYTECODE=1 ../.venvs/agrichat/bin/python -m pytest -q -p no:cacheprovider \
  --basetemp=/tmp/agrimoe-warmup-dev-tests-20261010-final \
  tests/test_tune_agrimoe_adaptation_warmup_dev.py
PYTHONDONTWRITEBYTECODE=1 ../.venvs/agrichat/bin/python -m ruff check --no-cache \
  scripts/tune_agrimoe_adaptation_warmup_dev.py tests/test_tune_agrimoe_adaptation_warmup_dev.py
```

**最终检查：71 passed，3 条第三方 deprecation warnings；ruff check 与 format 检查通过。**

默认系统 Python 缺 `rasterio`，首次收集失败；切换已安装的项目环境，无安装/修改依赖。第三方 SciPy/sklearn deprecation warnings 不来自本 fork。

**尚未验证**：真实 parent SHA/内容及实际 checkpoint tensor 完整恢复、真实 cache 的当前完整 SHA/名单、GPU UUID properties 的 runtime 表示、设备硬件独占与空闲状态、真实 BF16 数值行为、显存/性能、每个真实 role 是否逐步有非零梯度及实际更新、真实 calibration loss/生成及诊断 gate。测试通过不等于上述 runtime 验证通过，也不保证未来 launch 成功。依赖版本与全部 transitive package code 不由本注册完整锁定；受检源码修改、运行环境更换须先 review 并重新注册，而不是绕过 gate。
