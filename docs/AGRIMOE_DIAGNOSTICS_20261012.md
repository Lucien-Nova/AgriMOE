# AgriMoE 顺序诊断：完整结果与审计

日期：2026-10-12。状态：**COMPLETE，NO_PROMOTION_NO_TEST**。
监督与视觉流水线均退出0；独立完成审计通过；联合回归46 passed（14个依赖弃用warning）。

## 目的与边界

回答三个问题：能否学会同域监督、是否利用视觉信息、同预算下 MoE 是否优于 Dense。
这是开发诊断，不是新的正式 Test、独立确认或 SOTA 结果。
不修改正式三 seed 权重/预测/协议，不读取 Native confirmation references，
不覆盖 Native400，也不 signal 其他用户进程。

## 执行顺序

1. 从正式 Train-only 缓存按固定规则选择 CDDM/PlantExpertVQA 各16个唯一视觉组。
   检查有效标签、视觉值、文本截断和真实优化链，固定64更新、每更新8曝光。
   使用共同 seed20260911 epoch1 parent；该 parent 已训练，非从零拟合证明。
2. 从已有104 Development cohort 做正确/零视觉特征/错图像配对检查。
   实际预检发现 WHU-Hi-HongHu 的 HSI-only stratum只有1条，不能构造不同图像置换。
   在首次模型forward前注册修订，三臂共同排除此1条，固定103条；不依据模型输出筛选。
   该 cohort 已多次使用，仅支持探索性诊断，不能当作新独立确认。
   零视觉特征保留有效 mask，不等价于从模型结构移除图像输入。
3. 先核验既有同预算 Dense/MoE 训练对照；完整且契约相符时复用证据。
   真实 Dense 必须移除路由/专家并进行训练，不能只在推理时关残差。
   前置监督检查未通过；因此没有追加新架构训练，只复核既有已封存对照。

## 预算与解释

第一步上限64更新 × batch8 = 512 Train曝光；不按结果追加更新。
使用 fresh AdamW、BF16、clip1、router noise0，辅助监督权重0；没有改动现有 MoE正则实现，
语言损失、Stage2损失、MoE损失与总优化损失分别记录。事后探针证明现有 MoE正则实际归零。
监督诊断门槛：平均 teacher-forced 语言损失相对下降至少50%，最终 Train micro Token F1至少0.8。
未通过仅表示此初始化/配方/预算未证明拟合能力，不直接证明数据或架构有错。
图像诊断无参数更新，三臂全部预测 seal 后汇总评分。
所有具体输入/注册/代码 SHA256、执行状态与结果以新增独立产物为准。

## 1. 同域 Train 监督检查

共同 parent：正式 seed20260911 epoch1，SHA256
`5d96515d01e38d68987f673ea6d5e9426447860b1d4bd8613c322cd9580e06be`。
CDDM与PlantExpertVQA各16个唯一视觉组，两个数据集均覆盖六类任务；每源task0..3各3条、task4..5各2条。
答案实际token长度1..48；按task轮询、seeded identity hash固定选择，不按结果选择。
GPU1单卡，microbatch2、accum4、batch8；64更新、512曝光，每条16次。
bridge/LoRA/MoE LR均1e-4；AdamW betas(.9,.999)、eps1e-8、weight decay.01。
不解冻基础decoder；不扩数据、不延长预算。9个Qwen基座文件哈希与旧Dense/MoE注册完全相符。

| 指标 | 初始 | 固定64更新后 |
|---|---:|---:|
| Sample-balanced teacher-forced语言loss | 1.655037 | 0.504503 |
| Teacher-forced token accuracy | 0.528975 | 0.738484 |
| Train micro greedy Token F1 | 0.357807 | 0.599816 |
| Train greedy EM | 0.062500 | 0.343750 |
| 真实decoder答案标签契约检查 | 32/32 | 32/32 |
| Supervised tokens | 673 | 673 |

语言loss下降69.517%；通过loss下降至少50%的条件，但未通过最终F1至少0.8的条件。
**整体门槛FAIL，不追加更新，不晋级模型。**
64/64步均触发clip；三组每步均有非零梯度和实际参数更新。
标签检查通过真实LM pre-hook逐条核对未屏蔽标签=完整答案tokens+EOS，
token accuracy通过真实logits/shifted labels计算，而不是代理指标。

结论：模型能够学习这批监督，未发现这里的答案标签截断或优化链完全断开；
但该配方/初始化/预算没有实现充分greedy拟合。loss下降不等于生成正确，
不能据此宣称监督整体无误、架构错误或只是训练步数不够。

## 2. 配对视觉依赖检查

使用**原始不变epoch1 parent**，不是上一步拟合checkpoint；0 optimizer updates。
三臂各103条，使用统一formal prompts、greedy generation、相同mode-specific解码预算，
canonical token-MoE eval capacity2.0与已审计left-padding repair。
零视觉只清零缓存视觉tokens，保留安全mask，不等价于原生无图架构。
错视觉在同dataset/modality内确定性一对一置换，不改变问题、答案或语义字段；
103对donor/target视觉tokens SHA均不同，没有把同一缓存视觉表示作为错图。
缺失pair_id按注册规则回退到sample_id；并额外用视觉张量SHA验证差异。
不运行reference-conditioned LM forward；三臂预测写入、seal文件落盘后才进行答案评分。
routing是生成最终步诊断，不是teacher-forced回答tokens的routing统计。

| 臂 | Macro dataset-task Token F1 |
|---|---:|
| Correct visual | 0.226111 |
| Zero visual | 0.236167 |
| Wrong visual | 0.216641 |

分层paired bootstrap2000、seed20261013，strata(dataset,task_category)：

| 配对差值 | Estimate | 95% CI | 规范化预测变化比例 |
|---|---:|---:|---:|
| Correct − Zero | −0.010055 | [−0.026372, 0.005809] | 42/103（40.78%） |
| Correct − Wrong | +0.009470 | [−0.006476, 0.030988] | 35/103（33.98%） |

结论：改变图像确实改变输出，但没有证明正确视觉信息带来可靠得分收益；
不能说模型完全不使用图像，也不能把CI包含0解释为等效。
HSI-only样本被排除，不能给出HSI-only视觉依赖结论。
缓存loader可能反序列化包含其他分区的混合光谱包，但只索引/forward注册Development记录；
不声称底层没有反序列化其他分区数据。

## 3. 真实同预算 Dense/MoE 对照复核

复用`outputs/agrimoe_public_routes_dev_20261010_v3`已训练Dense与token-MoE。
两臂同Qwen2.5-3B、同epoch1 parent、同注册4096 Train流、32更新、batch128
（micro2×accum64）、fresh AdamW；共同bridge/LoRA LR1e-5，MoE额外LR1e-4。
旧两臂共同使用原辅助监督权重，不与本轮aux0监督检查作同条件因果对比。
Dense确实unwrap路由/专家，只保留shared FFN，随后训练bridge/LoRA，非推理时关残差。
Dense可训练参数5,478,681；token-MoE为9,243,657；不是参数/FLOPs匹配。
已重建并核验4096 Train、256 Calibration ordered ID注册与源码SHA，
验证完整32步、4096曝光、共同parent/fresh moments、checkpoints/summary冻结SHA。
历史每更新sample trace不存在；数据流一致证据来自pinned deterministic runner与重建IDs，
不是声称找到了不存在的运行时逐样本trace。

复用两臂同一256条已消费的Calibration开发诊断、canonical prompt/leftpad预测；
权重评估前后fingerprint一致。原始预测文本未保存，使用已冻结逐样本分数与预测hash重分析。
历史字段`numeric_f1`实际存的是所有答案的answer_token_f1，不是仅numeric任务F1。

| 臂 | Macro dataset-task answer Token F1 |
|---|---:|
| Dense | 0.294923 |
| Token-MoE | 0.357954 |

MoE − Dense：**+0.063030984**；paired bootstrap2000、seed20261013：
95% CI **[0.048856875, 0.077808162]**，two-sided p **0.00099950025**。
这是该MoE-aligned初始化、短程continuation与已消费同域cohort下的条件性净收益证据，
不是从零/多seed架构比较、独立确认、跨域Test提升或SOTA证据。
本轮为重分析，新增训练/forward均0；未因正值自动推广。

## 4. 确定实现问题：MoE正则生命周期

`agrimoe/models/language/qwen_bridge.py`第678–693行进入/退出routing context，
第694行在退出后调用`moe_controller.auxiliary_loss()`。
`QwenSemanticMoEController.route`的finally清空layer context；
`Revision2SemanticSparseMoE.auxiliary_loss`在context为空时直接返回0。

纯CPU最小复现：context内正则**0.02300000004**，退出后**0**；
AST核验确认实际bridge采用退出后读取的顺序。本轮64步MoE loss均0与之相符。
桥接源码SHA与历史注册一致，问题不是本轮修改冻结源码造成。
不应把配置中的balance/z-loss系数当作已经有效优化过的证据；
历史负载平衡也不能因此归因于这些实际归零的正则项。
**发现缺陷不证明修复一定涨点。没有修改该模型文件，没有追加修复训练。**

## 决策与论文用途

1. 保持正式三seed Test与mean±std主结果，不挑最好seed、不覆盖结果。
2. 暂不继续加模块、扩数据或延长本轮训练。
3. 下一轮优先单独注册最小生命周期修复与等预算对照；不得直接覆盖封存实现。
4. 其次定位视觉桥接/视觉信息有效性：输出对图像敏感但正确图像收益不可靠。
5. MoE不必立即删除：现有条件对照支持收益，但不能声称已形成强任务专门化。

论文可用于透明诊断/消融与方法审计；不能写成新的独立主表或SOTA结果。

## 执行、恢复与证据

只使用GPU1，无其他用户进程被signal；两段实际运行exit0，运行结束后GPU1无计算进程。
第一遍CPU prepare因线程超配仅终止自己的CPU进程，无数据包/模型forward/update；
第二遍限制OMP/MKL threads2后通过。视觉原104预检不具备合法错图条件，保留失败日志，
首次forward前按图像身份注册103修订；没有结果导向筛选。
独立verifier首次将缺失pair_id误判为相同图像，失败日志保留；修正fallback并加强视觉SHA检查后通过。
没有失败训练更新、自动重训或额外工程训练曝光。

关键注册：
- `configs/development/agrimoe_diagnostics_20261012_v1.json`
- `configs/development/agrimoe_supervision_diagnostic_20261012_v1.json`
- `configs/development/agrimoe_visual_cohort_amendment_20261012_v1.json`
- `configs/development/agrimoe_visual_diagnostic_20261012_v2.json`
- `configs/development/agrimoe_dense_moe_reanalysis_20261012_v1.json`

关键结果：
- `outputs/agrimoe_supervision_diagnostic_20261012_v1/evaluation.json`
- `outputs/agrimoe_visual_dependence_20261012_v2/result.json`
- `outputs/agrimoe_diagnostics_20261012_v1/dense_moe_reanalysis.json`
- `outputs/agrimoe_diagnostics_20261012_v1/moe_regularizer_lifecycle_probe.json`
- `outputs/agrimoe_diagnostics_20261012_v1/completion_audit.json`
- `outputs/agrimoe_diagnostics_20261012_v1/verification_tests.xml`
- `outputs/agrimoe_diagnostics_20261012_v1/paper_evidence_manifest.json`

独立复核入口（无模型forward/update）：
```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
/home/remote/anaconda3/envs/GFM/bin/python -m scripts.verify_agrimoe_diagnostics
```

该复核重算Train F1/EM、视觉逐样本评分/summary/配对bootstrap与错图置换、
Dense/MoE条件差值，验证实际预算、运行退出码、prelaunch seal及9项受保护资产。
记录的teacher-forced loss/accuracy属于运行时证据，不在复核中新增forward重跑。
正式aggregate保持SHA256 `490b66dceb761ed8ed481c6fe9836c411343cac7affb24f3a376c92108c10dbf`；
Native400保持SHA256 `9d569a58391ed10a845279da6952302e5099ed676ae622dd526cf209faa26a36`。
