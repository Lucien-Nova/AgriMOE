# 2026-10-10 自主优化恢复记录

用户明确恢复此前目标。外部注册五基线已经合并、seal、评分及统一比较完成，
证据在 `outputs/agrimoe_formal_comparison_audit_20261010_v2`。
本记录不声明整个优化目标完成或SOTA。

## 本轮真实进展

- GPU3仍有其他用户任务，原确认保留native400与adapted169断点，references未读。
- GPU2曾空闲，后因动态共享资源触发两次工程preflight拒绝；不干预他人进程。
- GPU2 resident工程验证采用每模型独立进程，native5/5、LoRA5/5输出完全等价，
  冻结参数完整字节指纹与已PASS的GPU3 streaming报告一致；未消费当前400cohort。
- 原native、donors以及GPU3原169预测不覆盖；GPU2输出为新注册的分段硬件continuation。
- GPU2注册SHA：`148b2b2d1e17b27309157a8bc56dad0ac38eac7adadfb85564d34855d22bc4c0`。
- GPU2实际worker PID2466484，最新已知adapted240/400；四臂seal前不打开references。
- 日志：`logs/native_gpu2_lora_then_confirmation_20261010_v3.log`。
- 同一入口会依次完成其余三臂、seal、原scorer/2000bootstrap/原gates，然后尝试
  创建新论文证据快照 `outputs/agrimoe_paper_evidence_20261010_v1`。
  快照不promote、不宣称Goal完成；模型线和硬件分段保持分开报告。

## 真正的正式3B AgriMoE优化实验

- 新入口 `scripts/tune_agrimoe_adaptation_warmup_dev.py`，不是Dense LoRA的确认。
- 同一正式seed20260911 epoch1 checkpoint参数，fresh AdamW两臂，无旧moments。
- control直接满LoRA/MoE LR vs warmup8（前8updates线性ramp），其他配置不变。
- 各32updates/4096exposures/micro4accum32；固定256calibration最后只诊断一次。
- Train/calibration cache、parent tensor/epoch1 history、模型文件SHA和有序ID名单的
  真实CPU核验通过；CLI返回 `VALIDATED_NO_MODEL_BUILD_OR_FORWARD`。
- 注册 `configs/development/agrimoe_adaptation_warmup_20261010_v1.json`。
- SHA：`c84f87c4a00b45c43c2604f053b2a6622f753e8d9808693a33ba21ba36898cb6`。
- 优化队列 `agrimoe_warmup_dev_after_confirm_20261010_v1` 已启动，确认报告存在、
  确认worker退出、GPU2无计算进程且显存>=30000MiB时才启动；不并发抢卡。
- 当前尚未训练，输出 `outputs/agrimoe_warmup_dev_20261010_v1` 尚不存在。
- 资源策略使用协作锁与实际进程所有权检查，不修改硬件compute mode；
  Default模式不宣称硬件级排他，出现外部进程即拒绝继续。

## 检查和边界

- warmup入口修改后74个合成测试通过，GPU2确认/证据打包相关76个测试通过。
- 真实CPU数据注册与CLI validate通过不等于模型build/GPU训练已通过。
- 训练失败留failure记录，不自动换预算或重跑；诊断改善也不是正式Test提升。
- 正式AgriMoE已完成Test不重跑、不用于选参；当前400确认不改成开发集。
- 旧GPU3/GPU4、原权重、正式训练入口及正式Test预测未修改。

## 本轮文件清单（不含运行日志和新输出产物）

- scripts/replay_native_resident_gpu2_isolated.py
- tests/test_replay_native_resident_gpu2_isolated.py
- scripts/seal_native_gpu2_isolated_replay.py
- tests/test_seal_native_gpu2_isolated_replay.py
- scripts/resume_native_dense_gpu2_confirmation.py
- tests/test_resume_native_dense_gpu2_confirmation.py
- scripts/register_native_gpu2_continuation.py
- tests/test_register_native_gpu2_continuation.py
- scripts/assemble_agrimoe_paper_evidence.py（更新）
- tests/test_assemble_agrimoe_paper_evidence.py（更新）
- scripts/tune_agrimoe_adaptation_warmup_dev.py
- tests/test_tune_agrimoe_adaptation_warmup_dev.py
- docs/AGRIMOE_WARMUP_DEV_EXPERIMENT_20261010.md
- docs/AGRIMOE_OPTIMIZATION_RESUME_20261010.md
- configs/formal_comparisons/stage3/native_resident_gpu2_isolated_replay_20261010_v1.json
- configs/formal_comparisons/stage3/native_dense_gpu2_resident_continuation_20261010_v1.json
- configs/development/agrimoe_adaptation_warmup_20261010_v1.json

## 后续实际状态（本轮末）

- adapted400/400已完成，no-image99/400已保存，wrong-image尚未开始。
- GPU2检测到新的外部进程，确认入口主动退出；不是参数/评分失败，references仍未读。
- 真实同注册`--check`再次PASS：checkpoint/完成臂/指纹/前缀校验通过。
- 已重新托管同注册断点续跑：`native_gpu2_confirmation_checkpoint_resume_20261010_v4`，
  日志`logs/native_gpu2_confirmation_checkpoint_resume_20261010_v4.log`。
- 优化queue更新为`agrimoe_warmup_dev_after_confirm_20261010_v2`，等待确认报告和GPU2空闲。
  旧queue按失败保护停止，新queue不重复已有训练（尚无训练输出）。
- 原native400 SHA未变，旧GPU3/GPU4预测均保留。
- 尚无确认评分或真实warmup训练结果，不能声明优化成功、模型promote或Goal完成。

## 用户明确允许GPU2共享后的资源修订

- 用户明确要求GPU2共用并立即挂任务；不再要求空卡。
- 独立资源修订注册：`configs/development/gpu2_shared_execution_20261010_v1.json`，
  SHA `d3dcf2a3569c565c7793832268941485c329f587952997ad19992137de194dc5`。
- 新启动器/测试：`scripts/run_gpu2_shared_agrimoe.py`、`tests/test_run_gpu2_shared_agrimoe.py`；
  相关保护测试9 passed。原科学注册、模型/精度、预测身份和gates不变。
- 共享登记绑定当前共用PID2582127的UID/start_ticks；PID复用、未登记新进程或显存不足拒绝。
- 本进程显存上限0.4，加载前free>=24000MiB，运行中free>=6000MiB。
- 资源修订作为独立receipt进入confirmation/训练结果，不把原exclusive配置冒充实际排他运行。
- 旧的两个独占等待会话已停止；实际共享worker2652859加载驻留模型，约16366MiB。
  对方PID2582127仍存活，约15789MiB，无终止或暂停对方任务。
- tmux `agrimoe_gpu2_shared_pipeline_20261010_v1`，
  日志 `logs/agrimoe_gpu2_shared_pipeline_20261010_v1.log`。
- 流水线顺序：断点确认->seal评分->证据快照->已注册control/warmup8。
  尚未出现确认评分或真实优化结果，不声称模型改进或Goal完成。
