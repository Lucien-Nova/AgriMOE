# AgriMoE Train / Development 有边界诊断与小实验计划

文件名按委托保留 `20261008`；只读核查日期：2026-10-09（Asia/Shanghai）。

## 1. 边界与证据

本次仅创建此报告。未运行模型、训练、新评分；未检查或操作 GPU 进程，尤其未处理 GPU7/GPU3；未修改现有源码、配置、冻结权重或协议。未读取 Retained/Formal Test predictions、Test references 或当前 400 确认 references，未计算其散列。Development acceptance 中的逐样本字段属于 Development，本报告只使用其汇总，不以 Test 指标选择任何超参数。**下述三个实验本次均未执行，计划不是结果。**

只读依据（相对仓库根目录）：
- `outputs/stage3_agrimoe_track_b_formal_v1/seed_{20260911,20260912,20260913}/train_summary.json` 与对应 `calibration_seed_*/calibration_summary.json`。
- `outputs/agrimoe_fullscale_development_20260917_v1/acceptance_result.json`（完整 4,867 条 Development acceptance，含其已记录的各基线汇总）。
- `configs/formal_comparisons/stage3/agrimoe_track_b_formal_v1.json`、`agrimoe_fullscale_training_gpu5_v1.json`；全量 manifest/cache 的 preflight/complete marker。
- `scripts/run_agrimoe_track_b.py`、`train_agrimoe_fullscale_v1.py`、`train_uft_r2s_w29_unified_batch1.py`、`diagnose_agrimoe_moe_residual_ablation.py`；`agrimoe/models/language/qwen_bridge.py`、`agrimoe/models/moe/{semantic_revision2,qwen_revision2}.py`。
- 7B：`scripts/train_qwen25_vl7b_rgb_pilot.py`、`smoke_qwen25_vl7b_agrimoe_train.py`、`evaluate_qwen25_vl7b_native_dense_development.py`、`run_w35_native_dense_fallback_gpu5.py`；实际存在的 `../实验方案/AgriMoE_Qwen2.5-VL-7B_RGB最小训练预注册协议_v1.json`。未跟随任何确认 references 路径。

## 2. 正式 3B semanticMoE 线

**模型身份。** 正式配置明确以 Stage 1 + 原始 Qwen2.5-3B-Instruct 为父本，Query-Former / projector / LoRA / router / 专家 delta 全部 fresh；`run_agrimoe_track_b.py::build_model` 使用 Qwen causal LM、Stage2 Query soft prefix，在 decoder 最后 1/3 层安装 shared dense + 四专家 Top-2 低秩残差。不是原生 Qwen-VL 图像接口，也不是下述 7B DenseLoRA。

### 已有 Train / calibration 结果

| seed | epoch1 → epoch4 Train mean loss | calibration loss | calibration macro dataset-task token F1 |
|---|---:|---:|---:|
| 20260911 | 2.65859 → 0.47932 | 0.50850 | 0.45697 |
| 20260912 | 2.90886 → 0.46943 | 0.50332 | 0.43224 |
| 20260913 | 2.85683 → 0.46895 | 0.49335 | 0.49922 |

三 seed 均记录 PASS、4×23,999=95,996 exposures、752 updates、batch4×accum32=128；calibration 各 2,283 条、nonempty=1。这些只证明记录中的预算完成和平均损失下降，**不证明生成质量或全程梯度稳定**。Train loss 包含辅助项，不能与 calibration loss 直接作严格泛化差值。calibration F1 跨 seed 差约 0.067，不能靠最优 seed 宣称稳健改善。CDDM task_4 calibration loss 为 1.19–1.35，明显高于多数 CDDM 子任务，适合检查训练覆盖及答案长度，但不是已经证明的数据错误。

### 可证实风险与待验证解释

- **Optimizer / 稳定性：** 正式入口只有 bridge 的前 38 update warmup；LoRA 在 update189 从 0 跳至 1e-5，MoE 跳至 1e-4，无独立 adaptation warmup。AdamW weight_decay=0.01，统一 clip=1.0。该入口未显式拒绝非有限 loss/gradient norm，摘要也没有 role 梯度、clip 频率、实际参数更新幅度；不能仅据 PASS 排除瞬态异常或角色间 clip 干扰。不能未经检查断言 AdamW 精度或 eps 已造成故障。
- **数据覆盖：** fresh-parent Train 仅 CDDM/PlantExpertVQA，四遍同一 23,999 条，按 `balanced_interleave` 每 epoch 排序；不是 95,996 个独立视觉组。需把重复 exposure 与视觉多样性分开统计。
- **视觉接口：** 3B 接收 `inputs_embeds` soft prefix，图像到语言依赖冻结视觉特征、Query-Former 和 projector；不像原生 VL 接收 processor 的像素/grid。`qwen_bridge.py::_language_inputs` 右填充，而独立 opt-in `agrimoe_development_repair.py` 已提供 generation 左填充修复。变长 batch 的解码存在接口风险；不能据修复文件存在就声称所有历史运行均受该问题影响。
- **路由：** 正式 semantic_start=0.6、ramp=0.2、task_mi_weight=0。calibration normalized entropy=0.99337–0.99964，task/expert MI≈0.00041–0.00103，concept/expert MI≈0.00023–0.00053。这是“负载近均衡、记录中的关联弱”，**不是专家有效或失效的因果证明**；modality MI=0 在这两个 RGB 数据集上不构成多模态路由失败证据。router 存在 capacity keep/drop 与视觉摘要 detach 路径，需观察 dropped_fraction、专家梯度和残差贡献，而非只追求 MI 增大。

### 全量续训候选：不是正式三 seed 的重跑

`train_agrimoe_fullscale_v1.py` 从 W35 续训，强制 95,996 exposures / 752 updates / micro1×accum128；preflight marker 记录 95,996 个唯一视觉组。配置配额为 PlantExpertVQA 80,000、Agriculture-Vision 9,996、BigEarthNet 4,000、SICKLE 1,600、WHU-Hi 400；没有新增 CDDM/EarthVQA/AgroInstruct exposure。generation=61,000、short=30,215、multi_choice=4,499、numeric=282，choice/numeric_range/bbox=0。这说明新增覆盖与 Development 不完全对齐，不说明旧 W35 没学过这些任务。

两个 phase 各自重建 AdamW、各自 5% warmup+cosine；首 phase 不读取 W35 optimizer 状态。跨 phase 重置 moment 是源码事实，但其负面影响待验证。两个 phase 的 train_roles 均没有 router；`configure_phase` 锁 router、noise=0，训练 expert_adapter 不能等价于训练 semantic router；fullscale 循环也没有 W29 的 differentiable_router_sidecar。该入口会拒绝非有限 gradient norm，较正式入口严格，但没有完整 clip/update 轨迹。

**完整 Development 验收未通过。** acceptance 的组合候选是 `generation->fullscale; 其余按 matched_language_loss 选择 fullscale/w28`，不是纯 fullscale raw：来源 fullscale=3,818、w28=1,049。primary macro dataset-task=0.408218；相对 W28 +0.014952，已记录 bootstrap CI95=[-0.005146, 0.037826]；相对 W36 -0.090612，CI95=[-0.113462, -0.068703]。generation=0.395503、short=0.331579。development/replacement gate 均 false、freeze_recommended=false；generation、short、macro 下限以及部分 dataset 防回退检查失败。**不能把增加唯一图像或降低 Train loss 当作已改善，也不能直接把组合候选失败归因于 MoE。** calibration token F1 与此 primary（generation 用 token F1，其余用 task_correct）口径不同，勿直接排名。

## 3. 7B DenseLoRA 线（独立实验身份）

实际 RGB pilot 的 `a0_native` 是原生 Qwen2.5-VL-7B + LoRA，无农业 branch；`a1_dense_bridge` 是单专家农业 bridge，不能将其改叫纯 DenseLoRA；a2/a3 另有 bridge MoE，更不能和正式 3B decoder semanticMoE 混用。native fallback 源码也明确不安装 Stage1、Dense FFN replacement 或 MoE。当前 GPU3/7 的运行状态及当前 400 确认结果不在本报告证据范围。

- 原生输入由 AutoProcessor/chat template 生成像素与 image_grid，固定 min/max_pixels=224²；监督 mask 限定 assistant 答案，检查 prompt prefix 一致与非空 labels。RGB pilot max_sequence_tokens=512；答案截断、224 分辨率细节损失需要按 Train 答案 token 数诊断，不能把 3B soft-prefix 风险直接套用到它。
- 实际预注册 pilot 是 768 exposures / 96 updates / accum8，LoRA rank16 q_proj/v_proj，LR=1e-5，AdamW betas=[0.9,0.95]、eps=1e-8、WD=0.01、clip1、10 update warmup+cosine；native vision 与 language base 冻结。它不等于 3B 的 752-update 预算，也不等于 fallback 的 AdamW WD=0 方案。
- pilot 拒绝非有限 loss、记录 role gradient norm，再统一 clip；该处没有显式对 clip 返回值作 finite gate。fallback 有 finite/nonzero gradient 检查，但还有 `optimizer_smoke_extra_exposure` 真更新；若借用此入口，必须将 smoke exposure 纳入预算，不能当零成本验证。
- 本次未读取 7B 运行结果，故不声称它已优于 3B、已稳定或确认通过；7B 纯 DenseLoRA 没有专家路由指标，应验收 LoRA 梯度/参数更新、视觉依赖与 Development 任务正确率。

## 4. 三个固定预算、单因素小实验（均未执行）

所有实验先锁定 parent、数据顺序/seed、prompt、解码、评分口径、输出新目录与一次性验收；禁止事后扩大预算、挑 checkpoint 或按 Test 调参。以下数值阈值是拟议诊断阈值，不替换既有 acceptance gate。

### E1：3B 全量冻结候选的专家残差因果消融（现有入口）

- **单因素：** 同一 checkpoint，仅将所有 routed specialist residual 权重在内存中归零；原 dense FFN、图像、prompt、decoder 不变。不是重新训练 Dense，也不写回 checkpoint。
- **预算：** seed20261008；每 dataset×task×answer-mode 最多4条，确定性选择；两条件各一遍，batch4、0 optimizer updates。样本总数由实际 strata 固定，不能伪称恰好固定 N；在 forwards 前封存 strata/sample count。
- **验收：** 使用现有入口的 primary macro、各 mode matched language loss、routing 和 paired bootstrap CI；残差保留条件 macro 比 dense-only 高≥0.01 且配对 CI 下界>0，才支持此小子集上有收益；否则“不足证据”，不直接全局关专家。两条件必须同 sample identities，parameter_updates=0。
- **命令：** 唯一现成可直接表达该实验的入口如下；只是待批准命令，本次不执行。先由协调者提供独占/获授权且非3/7的物理 GPU index，禁止复用默认可见 GPU：

```bash
cd /home/remote/lichen/code/AgriMoE/AgriMoE
: "${AGRIMOE_DIAG_GPU:?由协调者提供已授权的单个物理GPU编号}"
case "$AGRIMOE_DIAG_GPU" in ''|*[!0-9]*|3|7) echo '拒绝该GPU目标' >&2; exit 1;; esac
CUDA_VISIBLE_DEVICES="$AGRIMOE_DIAG_GPU" python -m scripts.diagnose_agrimoe_moe_residual_ablation \
  --config configs/formal_comparisons/stage3/agrimoe_fullscale_training_gpu5_v1.json \
  --checkpoint outputs/agrimoe_fullscale_training_20260915_v1/checkpoint_agrimoe_fullscale_train_only.pt \
  --output outputs/agrimoe_train_dev_e1_20261008/result.json \
  --device cuda:0 --samples-per-stratum 4 --batch-size 4 --seed 20261008
```

入口存在且 CLI 已源码核对；未验证依赖/runtime lineage 当前散列是否仍一致，不保证未来执行必然成功。该源码会生成 Development 结果及 progress/report，须使用全新目录，先审计其 lineage/development loader 仅触及允许数据；如会间接访问禁止 references，停止而非绕过验证。

### E2：3B 短续训的 LoRA/MoE adaptation warmup 对照（需实现）

- **单因素：** 在相同 epoch1 fresh-parent checkpoint 起点，对照现有 adaptation 直接满 LR，与仅 LoRA/MoE 在前8 updates 线性 ramp 到原 LR；bridge LR、AdamW 初始 moment 状态、clip、router schedule 全部一致。
- **预算：** seed20260911，同一4,096条 Train、micro4×accum32；每臂32 updates / 4,096 exposures；固定256条按 dataset×task 分层的 calibration 子集各评一次。它是训练机制诊断，不是正式752-update重跑。
- **验收：** 非有限 loss/grad=0；所有预期 role 有梯度/非零更新，固定窗口 clip 频率与 role update/parameter ratio 报告齐全；处理臂最初8步的最大未裁剪梯度不超过对照且校准 macro token F1 不下降超过0.01。仅降低 Train loss不能通过；校准改善≥0.01才值得继续，而非宣称正式改进。
- **入口状态：** `run_agrimoe_track_b.py` 硬锁四 epoch/752 updates，未提供短续训、起点 optimizer restore 或 adaptation warmup 参数；`train_agrimoe_fullscale_v1.py` 则锁不同 W35 lineage/预算。**需另行授权实现隔离 runner、保存/恢复一致 optimizer 状态与梯度审计，当前无可执行的 E2 命令**；不得虚构 `--max-steps` / `--resume-checkpoint` / `--moe-warmup`。

### E3：7B 原生 DenseLoRA LR 单因素 pilot（需新注册及 Dev 子集入口）

- **单因素：** 同一原生7B父本、同一训练顺序/seed，a0_native 的 LoRA peak LR 1e-5 对 5e-6；rank、WD、betas、pixel预算、scheduler、答案 mask 均不变，不添加 bridge/MoE。
- **预算：** 每臂768个 Train exposures、96 updates、accum8、warmup10，沿用真实 RGB pilot 可表示的预算；额外 smoke 真更新=0。两臂各一次固定256条 Development（dataset×task×answer-mode 分层、在运行前定名单），相同 greedy decoder，不增添 checkpoint 搜索。
- **验收：** frozen native 参数不变、LoRA 各 target 梯度/更新有限且非零、预算精确；Dev macro primary 提高≥0.01，generation F1/short task_correct 各不回退超过0.01，任一有足够样本的 dataset/task 不回退超过0.03；报告配对不确定性与答案截断率，256条仅作为筛查。
- **入口状态：** `train_qwen25_vl7b_rgb_pilot.py` 真实支持 `--protocol --protocol-sha256 --mode pilot --arm a0_native --output-dir --device`；学习率只能在 protocol 配置中指定，现有 protocol 又锁 outputs/implementation hash，不能原地改冻结协议或重用已运行目录。需另行授权注册两份新 protocol 和新输出目录。现有 `evaluate_qwen25_vl7b_native_dense_development.py` 强制完整4,867条，未提供256条子集入口，需实现/注册隔离 Dev 子集评估；**本报告不发明路径、hash、`--learning-rate` 或 `--limit` 命令，不提供尚不能执行的 E3 shell。**

## 5. 晋级与新独立确认

E1只作因果筛查；E2/E3只作机制与开发筛查，不能替换正式结论。固定的小样本通过后，最多推进一个预注册候选，按原完整 Development gate 验收，保留全部失败和 seed 信息。任何按上述结果选择新 LR、warmup、残差策略、padding/视觉分辨率，或继续复用同一 Development 进行多轮选择，都意味着新模型/新选择程序：冻结方案后需要另行授权、数据独立且未被选模触及的新确认。**当前400确认不得转成开发集，也不能在本计划中读取其 references/散列；已有确认不能为新增调参方案背书。** 独立确认未完成前，只能称 Train/Development 诊断改善；不得请求或用 Test 指标挑超参数。
