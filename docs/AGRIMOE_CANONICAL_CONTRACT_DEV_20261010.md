# AgriMoE fixed-canonical Development contract（2026-10-10）

## 定位与冻结边界

这是一个新的 Development inference protocol 接口，不是正式 Test 新版、不是新
holdout，也不是独立确认。当前交付只包含接口、CPU contract validation 和单测；尚未
运行模型/GPU、尚未生成 canonical predictions，也尚未注册或创建 canonical output。
不得把现有 Train contract probe 的 oracle 条件用于 promotion，也不得将本接口结果写成
SOTA 或 independent-confirmation 结论。正式 Test predictions/references 与旧
PlantDoc400 raw references 不在本协议输入中。

固定 science source 是：

- `configs/development/agrimoe_public_routes_dev_20261010_v3.json`
- SHA-256：`230891d5328b0c7008fe414f762ce6f51397480d024d6ecc1a711d0826ae0a6b`
- 有序 calibration identity：同一注册的 256 条；使用现有 warmup API 校验时只允许该
  已 pin SHA 的 Train/calibration cache，不发明 audit 字段或另选样本。

旧 `outputs/agrimoe_public_routes_dev_20261010_v3/<arm>/summary.json` 是各臂的
**raw-right group-mean baseline**。接口只核验其 registration SHA、checkpoint/summary
SHA、每组身份计数以及 256 条同 cohort；不打开或重建其裸 predictions/references，
也不把旧 group means 当作 paired observations。因此不伪造 paired CI。

## 唯一 canonical 方案

每个 arm 只执行一次、恰好 256 个 sample 的同一 fixed plan，不运行组合、不运行
oracle、不运行 optimizer、不扫描 calibration 超参：

1. 真实调用 `sanitize_sample(sample, format_question=True)`，其中包含真实
   `build_formal_prompt` schema formatting；保留 task semantics，去除 concept 输入。
2. 真实调用 `install_generation_repair`，generation 使用 left-padding repair。
3. 从 common epoch1 恢复后加载对应的精确 `checkpoint_pilot.pt`；Dense 先
   `unwrap_dense`，再用 `parameter_groups` 的 active keys 核验 tensor topology。
4. `configure_arm(model, arm, 32)` 完成 arm 的已注册训练末端 route 状态后，**仅在
   inference/eval 路径**把两个 MoE arm 的 `layer.config.capacity_factor` 与
   `layer.router.config` 同步设为 `2.0`。Dense 没有 capacity factor。训练原
   `cf=1.25` 不改，禁止把 eval 修订回写为训练配置，也不新增训练更新。
5. `requires_grad_(False).eval()`；`FrozenStreamingGuard` 在 generation 前后做完整
   byte fingerprint，变化即失败。
6. 每一臂由独立进程加载一次模型；worker 不循环加载另一模型，规避 bound-method
   引用与 CPU resident 自 cap OOM。GPU 资源由主 agent wrapper 管理，固定 contract
   是 GPU2、per-process fraction `0.25`、load free floor `14000 MiB`、resident free
   floor `6000 MiB`。本接口不要求永久排除 GPU2 或 `Exclusive_Process`。

因此报告必须同时标记四项 canonical factors：`public_semantics`、
`schemaformat_build_formal_prompt`、`leftpad_generation_repair`、
`eval_no_drop_capacity_factor_2_for_moe_only`。任何收益不得归因于单独的 padding
或语义因素。

## 评分与输出

评分使用实际 API `agrimoe.trainers.vision_language_trainer.answer_token_f1`；formal
parser 只用于 numeric `parsedcorrect` 与 `parsefail`。每条记录只允许保存：

- `id_sha256`、`dataset`、`task`、`answer_mode`；
- `numeric_f1`、`parsedcorrect`、`parsefail`、`predwords`；
- `prediction_sha256`。

不保存裸 prediction 或 reference。每臂 summary 按 dataset×task 给 count、numeric
answer-token F1、parsedcorrect、parsefail、predwords 及 macro。canonical summary
给出每臂相对**自己的旧 raw-right baseline** 的 macro/task delta；screening 界面固定
为 macro 至少 `+0.02` 且任一 task 不低于 `-0.02`。此外独立报告 canonical
`public_semantic_moe` 相对 canonical Dense 和 token-MoE 的同一 `+0.02/-0.02` rule，
不能为获通过降低门槛。两个报告都固定 `promote=false`，无 CI。

Train contract probe report 仅作为 provenance pin（96 Train、0 optimizer update、0
calibration/Test forward、non-promoting）；其 oracle 结果不会进入任何 gate 或比较。
报告还固定 `NoSOTA`、`NoIndependent`、`formal_test_used=false`、`train_updates=0`。

## CPU validate / 后续实际启动

默认模式只做源码、config、checkpoint、baseline、probe-report、cohort identity 和
resource-contract 校验，不 build model、不调用 forward：

```bash
cd /home/remote/lichen/code/AgriMoE/AgriMoE
python scripts/evaluate_agrimoe_canonical_contract_dev.py \
  --mode validate \
  --output-dir outputs/agrimoe_canonical_contract_dev_20261011_v1
```

如获准读取固定 SHA 的 Train/calibration cache，可额外验证 256 条有序 identity；仍
不 build model、不 forward：

```bash
python scripts/evaluate_agrimoe_canonical_contract_dev.py \
  --mode validate --verify-data \
  --output-dir outputs/agrimoe_canonical_contract_dev_20261011_v1
```

真实启动由主 agent 另行封装资源，每次只传一个 arm，示意命令如下（本交付没有执行）：

```bash
CUDA_VISIBLE_DEVICES=GPU-dbb4587e-0877-e8d9-dd1c-a1745db5d1f0 \
python scripts/evaluate_agrimoe_canonical_contract_dev.py \
  --mode run --arm dense \
  --config configs/development/agrimoe_public_routes_dev_20261010_v3.json \
  --config-sha256 230891d5328b0c7008fe414f762ce6f51397480d024d6ecc1a711d0826ae0a6b \
  --output-dir outputs/agrimoe_canonical_contract_dev_20261011_v1 \
  --gpu-uuid GPU-dbb4587e-0877-e8d9-dd1c-a1745db5d1f0 \
  --authorize-gpu-uuid GPU-dbb4587e-0877-e8d9-dd1c-a1745db5d1f0
```

`token_moe`、`public_semantic_moe` 分别是新的独立进程；全部 arm 完成后才运行
`--mode assemble`。本 worker 没有运行上述实际启动，也没有做 GPU actual run。

## 主agent完成验证（2026-10-11）

源码包装和注册审查已修复namespace __file__None兼容性、真实sample_identity API、
固定协议SHA与资源co-owner来源、不允许仅status相同复用输出、arm/protocol绑定、
数值合法性/重复IDs/FP_before_after/预先冻结权重FP/eval capacity核验。
完整GFM回归10 passed，真实CPUverify_data=true，新增paired统计在实际forward前注册。

协议：configs/development/agrimoe_canonical_contract_dev_20261011_v1.json，
SHA e25df6ba00cd91900105bb32293e69710d012852775cb5df7c4e800f1ce9f168。
资源owner UID来自既有获授权的资源注册及其SHA，不硬猜UID。
GPU2原25%cap、load14000/resident6000，训练capacity1.25和weights未变。

三模型独立进程实际完成，每臂256gen一次，退出均0，汇总统计退出0：
- Dense canonical F1=0.294923；旧raw-right=0.270379。
- Token MoE=0.357954；旧0.307021。
- Public semantic=0.353748；旧0.318284。
所有对自身旧接口的taskwise门槛失败，不promote。
Public-vs-Dense delta+0.058824，CI95[0.045495,0.072920]，Holm p0.001999；
但disease task回退-0.081699，完整门槛仍失败。
Public-vs-token delta-0.004207，CI95[-0.012385,0.002725]，p0.250875，无语义优势证据。
paired2000/seed20261011仅来自新canonical numeric records，旧baseline不伪造CI。
独立确认、训练seed不确定性及正式Test提升均不在此结果范围内。

实际输出：outputs/agrimoe_canonical_contract_dev_20261011_v1。
综合审计：outputs/agrimoe_paper_evidence_20261011_v5。
Goal未完成，没有新接受模型，下一学习型专家残差保护假设尚未执行。

## 下一可学习残差保护模块的边界

新增scripts/agrimoe_bounded_residual_gate.py及CPU测试，非现有结果改写。
public task gate只用公开task_id/mask，不按calibration表现手工设例外。
inherited model/experts被冻结，sigmoid保证gate在0..1，unknown task使用统一初始值。
shared FFN单次调用捕获原输出，g=0/1恢复共享/原残差端点；只gate参数可训练。
CPU回归4 passed（小模块/合成输入），未构建或训练真实AgriMoE gated模型。
尚无gate训练registration、updates、calibration或新独立确认，不promote、不宣称有效。
下一实验需单独预注册global和public-task gate、相同Train/预算、固定canon eval。
