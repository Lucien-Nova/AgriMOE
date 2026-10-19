# AgriMoE 论文级结果目标与自主决策边界

日期：2026-10-08（Asia/Shanghai）。本记录补充交接文档，不修改原实验注册。

## 目标

产出可审计、可复现、能够支撑明确论文结论的结果包。不得承诺正结果或 SOTA；
正式 AgriMoE、rejected development candidate、Native Dense+LoRA 必须分开报告。

## 受保护产物与数据边界

- 正式 Track-B 三 seed Test 已完成：不重跑，不选最佳 seed 当主结果。
- GPU4 原确认的 400 条 native predictions 保持原字节与 SHA256。
- 四臂全部完成并 seal 之前，不打开、解析或散列 confirmation references 文件。
- 不终止其他用户 GPU 进程，不在有其他计算任务时抢卡。
- 不修改冻结 adapter、模型精度、cohort、prompt、scorer 或预注册 gates。
- GPU3 迁移需另行注册，混合硬件事实必须写入报告，不标成 GPU4-only confirmation。

## 独立确认决策规则（沿用已有注册）

- adapted 相对 native 的 semantic macro delta >= 0.05。
- paired stratified bootstrap 的 95% CI 下界 > 0。
- 每个 task 的退步不超过 0.02。
- adapted 相对 no-image 的 macro drop >= 0.02。
- adapted 相对 wrong-image 的 macro drop >= 0.02。
- 全部通过才推进独立重复验证；任一失败不 promote，不扫描同一确认 cohort。
- 失败后的修复只使用 Train/开发集，新候选必须注册未触碰的独立确认数据。

## 当前自主执行顺序

1. 监控 GPU3 BF16 streaming 工程 replay。
2. v1 已因新增的 `_version` 审计无法访问 inference meta tensor 而失败；
   保留失败日志/注册，用存储权重审计修复 v2。未消费新的 400 图确认 cohort。
3. 工程等价性通过后，注册 GPU3 confirmation continuation，明确 native 来自 GPU4。
4. 完成其余三臂，逐样本持久化 checkpoint；seal 后才评分与 bootstrap。
5. 依据预注册 gates 决策，不利用正式 Test 进行训练选择。
6. RSGPT 保持运行；最终比较需核验样本身份、统一 evaluator、报告统计与训练资源差异。

## 最终交付验收

- 结果表标注模型线、样本集合、指标定义、seed 数与协议 SHA256。
- 四臂预测、seal、评分报告、bootstrap 和 gate 判定可追溯。
- MoE 贡献须有同 backbone/同训练预算的对照，不能归因于 Dense 的 backbone 升级。
- 尚未完成或缺权重的基线明确列为缺口，不写成已完成。
- 报告负结果、方差与限制；不根据已曝光的 Test 改提示词、选 checkpoint 或挑结果。

## 执行审计更新

- GPU3 streaming replay v2 PASS：native5/5、LoRA5/5 与归档输出完全一致；
  存储权重字节指纹未变；未消费400图确认集。
- GPU3 continuation 注册 SHA256：
  `2603eff96fe8ba46b0cbb9267ef17bf0b93f541a2c936e60ba6fb24b71943a80`。
  原GPU4目录只读，结果写入独立GPU3目录；native来自GPU4，其余三臂来自GPU3。
- CPU统一审计已完成：`outputs/agrimoe_formal_comparison_audit_20261008_v1/comparison_report.json`。
  188,743条身份对齐，原micro/macro指标复现；条件于冻结checkpoint的bootstrap显示
  正式AgriMoE三seed均值低于当前四个完成基线；RSGPT仍pending。
- Resident工程路径native5/5，但模型释放后仍保留约15,874MiB allocated；
  一次同步/清缓存修复未解决，因此停止该分支，回退已PASS的streaming路径。
  所有resident输出均为归档公开请求，未触碰当前400图确认references。
- 已启动GPU3冻结确认，tmux：`native_confirm_gpu3_20261008_v1`。
  日志：`logs/native_dense_gpu3_confirmation_continuation_20261008_v1.log`。
  尚未获得独立确认评分，不能声明candidate通过或promote。

## 监控与变更清单

- 已启用只读监控：`scripts/monitor_agrimoe_paper_goal.py`。
- journal：`logs/agrimoe_paper_goal_monitor_20261008_v1.jsonl`。
- 最新快照：adapted28/400，native400/400；references未读取，尚未seal/评分。
- Goal仍active，不能把本记录或CPU比较审计当作Dense独立确认已完成。

本轮代码/注册文件（运行日志与生成结果另列于上述目录）：
- `scripts/native_streaming_frozen_guard.py`
- `tests/test_native_streaming_frozen_guard.py`
- `scripts/resume_native_dense_gpu4_confirmation.py`（修改未消费的恢复入口）
- `tests/test_resume_native_dense_gpu4_confirmation.py`
- `scripts/replay_native_streaming_gpu3_v2.py`
- `tests/test_replay_native_streaming_gpu3_v2.py`
- `configs/formal_comparisons/stage3/native_bf16_streaming_replay_gpu3_20261008_v2.json`
- `scripts/resume_native_dense_gpu3_confirmation.py`
- `tests/test_resume_native_dense_gpu3_confirmation.py`
- `configs/formal_comparisons/stage3/native_dense_gpu3_confirmation_continuation_20261008_v1.json`
- `scripts/audit_agrimoe_formal_comparison.py`
- `tests/test_audit_agrimoe_formal_comparison.py`
- `scripts/native_bf16_resident.py`
- `tests/test_native_bf16_resident.py`
- `scripts/replay_native_resident_gpu3.py`
- `scripts/replay_native_resident_gpu3_v2.py`
- `configs/formal_comparisons/stage3/native_bf16_resident_replay_gpu3_20261008_v1.json`
- `configs/formal_comparisons/stage3/native_bf16_resident_replay_gpu3_20261008_v2.json`
- `scripts/monitor_agrimoe_paper_goal.py`
- `tests/test_monitor_agrimoe_paper_goal.py`
- `docs/AGRIMOE_PAPER_RESULT_GOAL_20261008.md`

原冻结协议、原confirmation脚本、原native400预测、原adapter及正式Test预测未修改。

## 自动续作：证据打包预检

- 新增 `scripts/assemble_agrimoe_paper_evidence.py` 与 `tests/test_assemble_agrimoe_paper_evidence.py`。
- 打包器/监控回归测试6 passed；真实partial confirmation预检按预期拒绝生成最终证据目录。
- 新快照：adapted39/400，references_read=False；确认进程仍存活。
- 完成四臂后使用：`python -m scripts.assemble_agrimoe_paper_evidence --output outputs/agrimoe_paper_evidence_20261008_v1`。
- 打包器不会读取原始references，且不自动promote模型、不自动声明Goal完成。
- 后续仍必须执行门槛决策、必要的Train/开发集工作及独立验证，不能把本预检当最终结果。

## RSGPT缺失分片安全交接

- shard2已完成16769条，completion预测SHA256：
  `fcece753e6b27150643c070b0f12138e72698d312f118d8782c01e4f9779296c`。
- 新增` scripts/run_rsgpt_shard1_gpu5_handoff.py`、对应测试及
  `configs/formal_comparisons/stage2/rsgpt_shard1_gpu5_handoff_20261008_v3.json`。
- 新配置SHA256：`0d7b4ab03493ae6b36fc5c5bb394cfd390f9116a54e1faf9b0df03ca3d86d275`。
- 固定shard1区间87365:104133；继承原shard0/shard2，不修改checkpoint、precision、prompt或decoder。
- 交接测试8 passed；真实check通过源分片核验，在GPU5外部进程检查处按预期停止。
- 等待tmux：`rsgpt_gpu5_shard1_handoff_wait_20261008_v3`，60秒检查、最多12小时。
- GPU5无计算进程、空闲>=30000MiB且上游completion存在才调用新入口；入口再次核验
  源completion、SHA、顺序、checkpoint，并拒绝仍活跃的旧shard1 Python进程。
- 这只是注册并托管安全交接；不能当作shard1完成、完整RSGPT已评分或Goal完成。
