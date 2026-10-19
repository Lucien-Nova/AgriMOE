# AgriMoE 实验状态与续作交接

- 快照时间：2026-10-08 13:45 CST
- 工作目录：`/home/remote/lichen/code/AgriMoE/AgriMoE`
- 用途：交给新的对话/代理继续实验、核验和论文结果整理
- 原则：以下状态以磁盘产物为准；不要根据旧聊天摘要覆盖已有文件。

## 1. 一页结论

当前必须区分三条不同实验线：

1. **正式 AgriMoE Track-B 三随机种子实验：已经完成。**
   - 三个 seed 均完成训练、校准和冻结 Retained Test 推理。
   - 每个 seed 都有 `188,743` 条预测。
   - 三 seed 聚合报告已经生成。
   - 这是目前最完整、最适合引用的 AgriMoE 正式结果。
2. **2026-09 全量开发候选：训练完成，但开发集替换门槛未通过。**
   - 不得称为最终模型，不得替换正式 AgriMoE。
   - `development_gate_passed=false`、`replacement_gate_passed=false`、`freeze_recommended=false`。
3. **2026-10 Native Dense + LoRA 候选：pilot 有明显提升，但独立确认未闭环。**
   - 冻结文件明确写着 `candidate_only_not_final_model=true`。
   - pilot 报告写着 `promote=false`。
   - 400 样本独立确认只完成 native arm；adapted/no-image/wrong-image 三臂未生成，预测尚未 seal，也未读取 references。
   - BF16 streaming loader 的工程等价性 replay 已通过，可用于安全恢复确认。

当前没有 AgriMoE 自有模型训练或确认进程运行。GPU2/GPU5 上正在运行的是 RSGPT 外部基线，不是 AgriMoE。

---

## 2. 正式 AgriMoE Track-B：已完成

### 2.1 冻结协议与模型结构

协议：

`configs/formal_comparisons/stage3/agrimoe_track_b_formal_test_v1.json`

协议中的模型定义：

- fresh Query-Former and projector；
- Qwen2.5-3B；
- semantic Top-2 residual MoE；
- 4 个 specialists；
- `top_k=2`；
- `capacity_factor=1.25`；
- specialist adapter rank 16。

训练/测试边界：

- Train 和 calibration 仅使用 CDDM、PlantExpertVQA 的注册数据；
- Retained Test 禁止用于训练、校准、提示词选择或模型选择；
- 正式 Test 使用 greedy generation，`max_new_tokens=96`；
- 正式 Test 中 `optimizer_steps=0`、`parameter_updates=0`。

协议 SHA256：

`4c9fe030bccc88c5d770ab7a455f206d21c66821b2ee20ce83109d3977ef2f89`

### 2.2 三随机种子训练

根目录：

`outputs/stage3_agrimoe_track_b_formal_v1`

所有 seed：

- 4 epochs；
- 每 epoch 23,999 条训练记录；
- 752 optimizer updates；
- effective batch size 128；
- `sealed_test_used=false`。

| Seed | 最终 epoch mean loss | checkpoint SHA256 |
|---:|---:|---|
| 20260911 | 0.4793214705 | `6eb8dd122a39f8f0531871adb3a8ec394eabe6e40532dc21315c12a75013a74a` |
| 20260912 | 0.4694339964 | `d538fbfaa5e46f9ad198d72cb896d3e0e3c9787b7ce01206aafe1d78f43544f3` |
| 20260913 | 0.4689450964 | `d6d6ab68819a6c9b17403a3fa92007f0429c584de15708ab5d92be013e9e3152` |

训练汇总：

- `outputs/stage3_agrimoe_track_b_formal_v1/seed_20260911/train_summary.json`
- `outputs/stage3_agrimoe_track_b_formal_v1/seed_20260912/train_summary.json`
- `outputs/stage3_agrimoe_track_b_formal_v1/seed_20260913/train_summary.json`

### 2.3 校准结果

校准未执行参数训练，三份报告均写有：

- `training_performed=false`；
- `calibration_used=true`；
- `sealed_test_used=false`。

| Seed | macro dataset-task token F1 | macro dataset-task loss |
|---:|---:|---:|
| 20260911 | 0.4569660009 | 0.5042244518 |
| 20260912 | 0.4322357848 | 0.4991417963 |
| 20260913 | 0.4992245929 | 0.4889050151 |

报告位于：

`outputs/stage3_agrimoe_track_b_formal_v1/calibration_seed_<SEED>/calibration_summary.json`

### 2.4 正式 Retained Test 结果

正式输出目录：

`outputs/agrimoe_track_b_formal_test_v1`

每个 seed 都完成 `188,743` 条预测：

| Seed | predictions rows | predictions SHA256 |
|---:|---:|---|
| 20260911 | 188,743 | `0de0f38c682ec129dfa5aca644e42567ebe6abea4b19296ab5ff3a4837d81ef3` |
| 20260912 | 188,743 | `23b6da5364ecc884b46a2b5e99fdaad430c7aa5bc71133b4b1ae0a030c9089dd` |
| 20260913 | 188,743 | `decdbc896392ff8dab2a82ecf175fd512e1f79b703803aaee1bb25274349bd58` |

单 seed micro 指标：

| Seed | Exact Match | Token F1 | ROUGE-L | Task Correct | Parse Failure |
|---:|---:|---:|---:|---:|---:|
| 20260911 | 0.0876058980 | 0.2678496496 | 0.2532127983 | 0.0876588801 | 0.0331138108 |
| 20260912 | 0.0194285351 | 0.1980680272 | 0.1794212858 | 0.0194497279 | 0.0737828688 |
| 20260913 | 0.0207795786 | 0.1452591417 | 0.1308654172 | 0.0207795786 | 0.0655070652 |

三 seed aggregate（mean ± sample std）：

| 指标 | Micro | Macro-task |
|---|---:|---:|
| Exact Match | 0.0426046705 ± 0.0389780603 | 0.0838252955 ± 0.0437492520 |
| Task Correct | 0.0426293955 ± 0.0390023459 | 0.0839007103 ± 0.0438271063 |
| Token F1 | 0.2037256062 ± 0.0614907660 | 0.1410699455 ± 0.0375222522 |
| ROUGE-L | 0.1878331671 ± 0.0616059269 | 0.1327884506 ± 0.0377854201 |
| Parse Failure | 0.0574679149 ± 0.0214933483 | 0.2254991917 ± 0.0806613024 |

聚合报告：

`outputs/agrimoe_track_b_formal_test_v1/aggregate_report.json`

聚合报告 SHA256：

`490b66dceb761ed8ed481c6fe9836c411343cac7affb24f3a376c92108c10dbf`

三 seed routing aggregate：

- expert load mean：`[0.2662604650, 0.2505413791, 0.2524467260, 0.2307514250]`；
- load CV：`0.1359368463 ± 0.0065727764`；
- normalized entropy：`0.9933032990 ± 0.0005522017`；
- task/expert mutual information：`0.0038510097 ± 0.0018567246`；
- dataset/expert mutual information：`0.0007266583 ± 0.0005240609`；
- concept/expert mutual information：`0.0`。

这表明专家负载较平衡，但 routing 与任务/数据集的互信息很低；论文中不能把它描述成已经证明了强专家专门化。

### 2.5 正式结果的审计注意事项

最初的 `aggregate_watcher.log` 曾因三个 seed 的 routing trace `sample_count` 不相同而报错：

`ValueError: non-identical frozen count for sample_count: [166491, 166019, 168059]`

随后使用聚合修复/重跑生成了有效的：

`outputs/agrimoe_track_b_formal_test_v1/aggregate_report.json`

当前 aggregate report 的 aggregation rule 是：

`mean and sample standard deviation across the three frozen seeds; no Test-based selection`

不要仅根据旧 watcher 的报错误判正式结果未完成；但论文审计说明中应保留这一历史，并说明 routing trace count 被作为可聚合统计量处理，而不是要求三个 seed 完全相同。

---

## 3. 2026-09 全量开发候选：完成但拒绝替换

### 3.1 训练

训练结果：

`outputs/agrimoe_fullscale_training_20260915_v1/result.json`

SHA256：

`7dfbc620f3ec123a83b41074675b7534fbb7f720fc95a4477caa57c0137861a6`

主要事实：

- status：`AGRIMOE_FULLSCALE_TRAINING_COMPLETED_DEVELOPMENT_PENDING`；
- sample exposures：95,996；
- optimizer steps：752；
- micro batch size：1；
- gradient accumulation：128；
- checkpoint：`outputs/agrimoe_fullscale_training_20260915_v1/checkpoint_agrimoe_fullscale_train_only.pt`；
- checkpoint SHA256：`53fe39fc236e137cb62db910f2e121ff9147d06c54e723a4935a9ef0dd1787e3`；
- development/test/formal-test forward 均为 0（训练阶段没有偷看评测集）。

### 3.2 开发集评测

报告：

`outputs/agrimoe_fullscale_development_20260917_v1/acceptance_result.json`

SHA256：

`d67d7cd96e47b8dad6ca51228adee4ec904d853288dfdd8017603b67c341eae2`

样本数：4,867。

| Arm | Micro EM | Micro Token F1 | Micro ROUGE-L | Macro-task Token F1 |
|---|---:|---:|---:|---:|
| fullscale W28 frozen-loss selector | 0.170947 | 0.421365 | 0.381605 | 0.408448 |
| cross-fitted group prior V28 | 0.173207 | 0.423339 | 0.382098 | 0.392031 |
| W35 raw | 0.154099 | 0.471581 | 0.432015 | 0.453270 |
| W36 W35-loss selector | 0.211013 | 0.522186 | 0.482461 | 0.504972 |

门槛结论：

- `development_gate_passed=false`；
- `replacement_gate_passed=false`；
- `freeze_recommended=false`。

与 W28 的 paired macro dataset-task 差：

- difference：`+0.0149521`；
- 95% CI：`[-0.0051462, 0.0378258]`；
- two-sided p：`0.1529235`；
- 不显著。

与 W36 的 paired macro dataset-task 差：

- difference：`-0.0906122`；
- 95% CI：`[-0.1134616, -0.0687028]`；
- two-sided p：`0.0009995`；
- 明显更差。

因此该候选不得替换当前冻结方案。

### 3.3 MoE residual ablation

报告：

`outputs/agrimoe_moe_residual_ablation_20260920_v1/result.json`

在 104 个开发样本上，dense-only 相对 semantic-MoE：

- macro dataset-task difference：`-0.0481236`；
- 95% CI：`[-0.0914425, -0.0080014]`；
- p：`0.01999`；
- 80/104（76.9%）预测发生变化。

注意：这是一项小规模开发消融，不能直接当成 Retained Test 主结论。

---

## 4. 2026-10 Native Dense + LoRA 候选：独立确认未完成

这条线使用的是 **native Qwen2.5-VL-7B + attention LoRA16**，不是第 2 节正式 AgriMoE 的 Qwen2.5-3B semantic Top-2 residual MoE。文档和论文中不得混称。

### 4.1 Pilot

报告：

`outputs/native_dense_joint_pilot_gpu5_20261004_v2/pilot_report.json`

训练/评测：

- fit count：4,096；
- validation count：320；
- optimizer updates：512；
- mean loss：1.3156243769；
- test forwards：0；
- development forwards：0；
- references 在 prediction seal 后读取。

| Arm | EM / Task Correct | Token F1 | ROUGE-L |
|---|---:|---:|---:|
| native | 0.053125 | 0.153685 | 0.129720 |
| native LoRA | 0.231250 | 0.501434 | 0.485645 |

但报告明确写有：

- `promote=false`；
- `next_action=REVIEW_TASKWISE_OUTPUTS_AND_REGISTER_INDEPENDENT_CONFIRMATION`。

所以 pilot 只能作为候选依据，不能当最终确认。

### 4.2 冻结候选

冻结文件：

`outputs/native_dense_joint_candidate_freeze_20261004_v1/freeze.json`

SHA256：

`d82da022981a1c47bb48fff15d9629ffd1796627e5e3ecbe37a0ec51e7f01c84`

关键字段：

- status：`NATIVE_DENSE_JOINT_CANDIDATE_FROZEN`；
- model root：`/home/remote/lichen/code/AgriMoE/models/Qwen2.5-VL-7B-Instruct`；
- adapter：attention LoRA16；
- checkpoint rule：固定 final 512 updates，不是 validation-selected checkpoint；
- `candidate_only_not_final_model=true`；
- confirmation 中禁止新训练。

Adapter 权重：

`outputs/native_dense_joint_candidate_freeze_20261004_v1/adapter/adapter_model.safetensors`

Adapter SHA256：

`2c8e412bdcea25f8cb1cfe60609d038cbd56b85f077562414a9b34f90e949fef`

### 4.3 冻结独立确认 cohort

Manifest：

`outputs/native_dense_confirmation_cohort_20261004_v2/manifest.json`

SHA256：

`5a2ffce3741f096e77f8dcfb3aa50cc1712e49e6684c0da870fdd85d6eb3bce8`

样本数 400，分层：

- health healthy：100；
- health diseased：100；
- species direct：100；
- species named judgment：100。

Manifest 记录：

- `passed=true`；
- 与 joint fit/feedback 的 exact overlap 为 0；
- perceptual neighbor 为 0；
- public SHA256：`d70d98834b7b72ef0afb0f3e5b0aea8d46b3323ccf5e56d566e622004d55d65c`；
- references SHA256：`2cf42b897eb9552a5f7739bd55dd7bdbfa66476cefd7082bdec703cdf125af82`。

### 4.4 BF16 streaming loader 工程 replay

输出目录：

`outputs/native_bf16_streaming_engineering_replay_gpu4_20261004_v1`

报告：

`outputs/native_bf16_streaming_engineering_replay_gpu4_20261004_v1/replay_report.json`

报告 SHA256：

`5983268c15f13f44555ebf5d4a9ee25628356459574adfc9776c6e1dca695b05`

结果：

- status：`NATIVE_BF16_STREAMING_ENGINEERING_REPLAY_COMPLETE`；
- `passed=true`；
- native 5/5 与 archived direct loader 输出完全一致；
- native LoRA 5/5 与 archived direct loader 输出完全一致；
- BF16、无量化；
- GPU4-only；
- replay 没有读取 reference answers，也没有计算性能指标。

Validated loader：

`agrimoe/models/language/native_bf16_streaming.py`

当前 SHA256：

`88cb4353518338dd83c99f97e892f5f79f1df14996d5f8b879051f5d35b58143`

### 4.5 400 样本确认的精确中断点

部分输出目录：

`outputs/native_dense_gpu4_confirmation_20261004_v3`

已有文件：

| 文件 | 状态 / SHA256 |
|---|---|
| `native_predictions.json` | 400 条完整；`9d569a58391ed10a845279da6952302e5099ed676ae622dd526cf209faa26a36` |
| `donors.json` | `5a480dcb4fbc582a5e85204c31ae91c486dd13477da9895192d43b4da8b5341a` |
| `inference_started.json` | `77185d4688b4c0c6fa2ba0ce8d196cca5133f76764ebe65c4a1ca20b67096850` |
| `progress.json` | `5a8cbe6c295900f008541e6037eed2e16b65fc1bdaaa4553062a5a09e241940e` |

`progress.json` 当前为：

```json
{
  "phase": "FROZEN_CONFIRM_PREDICT",
  "arm": "native",
  "references_read": false
}
```

尚不存在：

- `adapted_predictions.json`；
- `adapted_no_image_predictions.json`；
- `adapted_wrong_image_predictions.json`；
- `prediction_seal.json`；
- `scoring_started.json`；
- `confirmation_report.json`。

失败原因：direct loader 在加载 adapted model 时触发 Transformers allocator warmup CUDA OOM，尝试额外分配 14.41 GiB。日志：

`logs/native_dense_gpu4_confirmation_20261004_v3.log`

配置：

`configs/formal_comparisons/stage3/native_dense_gpu4_confirmation_20261004_v3.json`

配置 SHA256：

`9b9e65b7e6ae9934b51e5515c6e00550790be6f9256aa69d5eb167c9bdbe75e3`

旧 direct-confirm 实现：

`scripts/confirm_native_dense_gpu4.py`

当前 SHA256：

`5eb6f2aad2cd8c895a9ba6576951ac190c0f35c12c3c7d422cc2375cb8f15b33`

---

## 5. 下一段对话应如何继续 Native Dense 确认

### 5.1 不允许做的事情

1. 不要重跑 native arm；已有 400 条输出且 SHA 已固定。
2. 不要在四臂预测 seal 之前读取 `references.json`。
3. 不要改变 cohort、prompt、scorer、adapter 或模型精度。
4. 不要量化，不要 CPU/disk offload，不要改成其他 GPU 后冒充 GPU4 confirmation。
5. 不要把 pilot 指标写成独立确认指标。
6. 不要修改已有 `native_predictions.json`。
7. 不要在 GPU4 有其他用户任务时抢卡或终止其他用户进程。

### 5.2 推荐恢复方案

现有 `confirm_native_dense_gpu4.py` 不具备从 native-only 部分输出安全恢复并切换 streaming loader 的完整契约。下一段对话应先实现一个最小、可测试、fail-closed 的恢复入口；不要直接手工拼结果。

恢复入口应完成：

1. 校验 v3 config SHA256；
2. 校验 freeze、cohort public、cohort references 的注册 SHA；
3. 校验输出目录中只存在上述允许的部分文件；
4. 校验 `native_predictions.json` 恰好 400 条且 SHA 为注册值；
5. 校验 `progress.json.references_read=false`；
6. 使用已经通过 replay 的 `load_native_bf16_streaming` 加载 adapted 模型；
7. 依次生成：
   - adapted；
   - adapted-no-image；
   - adapted-wrong-image；
8. 每个 arm 独立原子写入，支持断点恢复，并校验 sample ID/order；
9. 四臂齐全后先生成 `prediction_seal.json`；
10. seal 成功后才允许读取 references；
11. 使用原 scorer 计算指标、paired bootstrap 和预注册 gates；
12. 生成 `confirmation_report.json` 和最终 `progress.json`。

预注册 gate 可从 `scripts/confirm_native_dense_gpu4.py` 的 `score`/gate 逻辑复用，包括：

- adapted 相对 native 的 semantic macro 提升；
- taskwise 非劣门槛；
- no-image macro drop 至少 0.02；
- wrong-image macro drop 至少 0.02。

### 5.3 启动前只读检查命令

```bash
cd /home/remote/lichen/code/AgriMoE/AgriMoE

nvidia-smi -i 4 --query-gpu=index,uuid,memory.used,memory.free,utilization.gpu \
  --format=csv,noheader

nvidia-smi -i 4 --query-compute-apps=pid,process_name,used_memory \
  --format=csv,noheader

sha256sum \
  configs/formal_comparisons/stage3/native_dense_gpu4_confirmation_20261004_v3.json \
  outputs/native_dense_gpu4_confirmation_20261004_v3/native_predictions.json \
  outputs/native_dense_joint_candidate_freeze_20261004_v1/freeze.json \
  outputs/native_dense_confirmation_cohort_20261004_v2/manifest.json \
  agrimoe/models/language/native_bf16_streaming.py

cat outputs/native_dense_gpu4_confirmation_20261004_v3/progress.json
```

截至本快照，GPU4 曾短暂空闲，但它是共享卡，状态随时变化；必须在实际启动前重新检查。

---

## 6. 外部基线与当前 GPU 任务（避免误操作）

### 6.1 RSGPT 正在运行

RSGPT 当前采用分片并行，不能重复启动相同区间，也不能终止其进程。

截至 2026-10-08 13:45 CST：

| 分片 | 区间 | GPU | 行数 |
|---|---:|---:|---:|
| shard0 | `[70597, 87365)` | GPU2 | 452 / 16,768 |
| shard1 | `[87365, 104133)` | 暂未运行 | 0 / 16,768 |
| shard2 | `[104133, 120902)` | GPU5 | 1,367 / 16,769 |
| 历史尾段 | `[120902, 188743)` | 已完成 | 67,841 / 67,841 |

主配置：

`configs/formal_comparisons/stage2/rsgpt_parallel_gpu245_resume_20261008_v1.json`

GPU4 UUID 修复配置：

`configs/formal_comparisons/stage2/rsgpt_parallel_gpu245_resume_gpu4fix_20261008_v2.json`

当前主要 RSGPT Python PID（必须重新核对后才可引用）：

- GPU2 shard0：`2499713`；
- GPU5 shard2：`2013159`。

### 6.2 已有外部基线状态

- GeoChat：完成并评分；
- SkyEyeGPT：完成并评分；
- LHRS-Bot-Nova：完成并评分；
- RSGPT：运行中；
- LHRS-Bot：缺少精确官方发布权重，仍应标记 blocked，禁止近似替代。

已有基线摘要指标（这些运行通常 `n_scored=5000`，不能未经统一口径直接与 AgriMoE 188,743 全量三-seed aggregate 横比）：

| 方法 | Exact Match | Char F1 | Soft Semantic Accuracy | ROUGE-L F1 |
|---|---:|---:|---:|---:|
| GeoChat | 0.0508 | 0.25241464 | 0.4464 | 0.25881154 |
| SkyEyeGPT | 0.0004 | 0.02870726 | 0.0000 | 0.02340536 |
| LHRS-Bot-Nova | 0.0434 | 0.25129294 | 0.4368 | 0.24936200 |

在最终论文表格前，必须统一 evaluator、样本集合和字段定义，并做 paired significance；不能把 `token_f1`、`char_f1`、`soft_semantic_accuracy` 混为同一指标。

---

## 7. 推荐后续优先级

1. **保持 RSGPT GPU2/GPU5 分片运行并监控。**
2. **为 Native Dense confirmation 实现 streaming-resume 恢复入口和测试。**
3. GPU4 安全可用时完成 adapted/no-image/wrong-image 三臂。
4. 四臂 seal 后读取 references、评分并输出独立确认报告。
5. RSGPT 完成后严格验证分片无重复、无缺口、顺序和 checkpoint identity，再原子合并。
6. 补齐统一口径的外部基线表和 paired bootstrap/significance。
7. LHRS-Bot 在精确发布权重不可得时继续明确标记 blocked。
8. 论文中分别报告：
   - 正式 AgriMoE Track-B 三-seed结果；
   - rejected fullscale development candidate；
   - Native Dense 候选的独立确认结果（只有确认完成后才可写）。

---

## 8. 快速状态核验命令

```bash
cd /home/remote/lichen/code/AgriMoE/AgriMoE

# AgriMoE 正式三 seed 行数
wc -l outputs/agrimoe_track_b_formal_test_v1/seed_*/predictions.jsonl

# 正式 aggregate 核心指标
python - <<'PY'
import json
p='outputs/agrimoe_track_b_formal_test_v1/aggregate_report.json'
d=json.load(open(p))
print(d['status'])
print(d['sample_count'])
print(d['metrics']['micro'])
print(d['metrics']['macro_task'])
print(d['policy_audit'])
PY

# Native Dense 确认边界
cat outputs/native_dense_gpu4_confirmation_20261004_v3/progress.json
find outputs/native_dense_gpu4_confirmation_20261004_v3 -maxdepth 1 -type f -printf '%f\n' | sort

# RSGPT 当前分片行数
wc -l \
  outputs/external_single_run_formal_test_v1/rsgpt_gpu245_shard0_20261008_v1/predictions.jsonl \
  outputs/external_single_run_formal_test_v1/rsgpt_gpu245_shard2_20261008_v1/predictions.jsonl

# 只读 GPU/进程检查
nvidia-smi
ps -eo user,pid,ppid,stat,etime,%cpu,%mem,args | \
  grep -E 'run_rsgpt_parallel|native_dense|streaming' | grep -v grep
```

---

## 9. 交接时最容易犯的错误

- 把正式 AgriMoE Track-B 与 Native Qwen2.5-VL-7B Dense+LoRA 候选当成同一个模型；
- 看到 fullscale 训练完成就忽略其 acceptance gate 已失败；
- 把 Native Dense pilot 的高指标当作独立确认结果；
- 在四臂 prediction seal 前读取 references；
- 重跑或覆盖已经完整的 400 条 native predictions；
- 使用 direct loader 再次触发相同 allocator warmup OOM，而不复用已验证的 streaming loader；
- 看到旧 aggregate watcher 报错就误判三-seed正式结果不存在；
- 重复启动 RSGPT 相同区间或杀掉其他用户 GPU 进程；
- 将不同 evaluator 的 token F1、char F1、semantic accuracy 直接横向比较。
