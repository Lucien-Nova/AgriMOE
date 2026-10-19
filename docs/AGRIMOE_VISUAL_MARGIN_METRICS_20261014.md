# AgriMoE 视觉 margin 单因素实验

日期：2026-10-14。训练及预测退出码0，独立CPU审计AUDIT_PASS，预注册继续门槛FAIL。仅已消费Development探索结果，不是独立确认或SOTA证据。

## 合同与预算

- 注册：`configs/development/agrimoe_visual_margin_20261014_v1.json`；输出：`outputs/agrimoe_visual_margin_20261014_v1/`。
- 同AgriMoE Qwen2.5-3B fixed parent初始化，bridge/attention LoRA/residual Top-2 MoE均LR1e-4；不涉及Native7B候选。
- 同512条唯一Train视觉组、相同顺序，两源各256；每臂64updates，micro2×accum4=effective8，fresh AdamW、seed20261013、clip1、BF16、无warmup，固定final64 checkpoint。
- control为正确图像sample-balanced LM加正确图像MoE正则；candidate额外加 `0.1 * mean(mask * relu(0.1 + correct_per_sample_LM - wrong_per_sample_LM))`。mean分母是整个微批样本数，错图MoE正则不加入。
- 两臂均执行错图forward；control错图no_grad，candidate保留梯度。相同forward数和更新数，不是相同backward FLOPs。
- 512条Train中80条满足短task1实体条件。donor仅同source/task的固定Train，答案signature不交、不同视觉哈希及pair；允许复用，reuse_count31。词汇不交不是不同物种或真实负例的证明，存在假负例风险。
- 合计128updates、2048训练sample-forwards、1024正样本标签曝光、1024反事实forward；额外forward不是新增数据。两臂各256条已消费Development生成，共512生成。
- 预测共同seal后评分。greedy96/min2、固定evaluator；没有改标签、答案别名或评分规则。

## 指标比较

Macro F1为macro dataset-task，不能与外部全Test的macro-task直接横比。植物识别F1为两源43条样本加权均值。

| 模型 | Macro Token F1 | Micro Token F1 | Micro EM | 植物识别F1 | PlantExpert task1 F1 |
|---|---:|---:|---:|---:|---:|
| frozen parent | 0.412925 | 0.417435 | 0.140625 | 0.637209 | 0.296825 |
| 本轮joint | 0.441609 | 0.446541 | 0.191406 | 0.591916 | 0.180272 |
| visual margin | 0.460597 | 0.465643 | 0.195313 | 0.568660 | 0.132653 |

| 比较（candidate−before） | Macro F1 gain | 95% paired CI | 最差task类别变化 | 门槛 |
|---|---:|---|---:|---|
| 对本轮joint | +0.018987 | [+0.001303, +0.037217] | -0.023256 | FAIL |
| 对frozen parent | +0.047672 | [+0.022335, +0.072452] | -0.068549 | FAIL |

Bootstrap按dataset-task分层配对重采样2000次，seed20261013；上述CI是重复消费Development的条件性探索证据，未校正历次方案搜索，不代表独立泛化确认。

| candidate−joint | 描述task0 | 植物task1 | 健康task2 | 疾病task3 | 症状task4 | 推理task5 |
|---|---:|---:|---:|---:|---:|---:|
| Token F1变化 | +0.056276 | -0.023256 | +0.049320 | -0.000090 | +0.014344 | +0.017880 |

## 决策

- 整体Macro F1提升1.899个百分点，CI下界大于0，但小于预注册2个百分点门槛；植物task1下降2.326个百分点，超过2个百分点保护线。因此不是合格改进候选。
- PlantExpert task1相对joint下降4.762个百分点，相对parent下降16.417个百分点。不能以描述/健康任务上涨掩盖目标source退化。
- 相对parent整体提升4.767个百分点，但植物task1下降6.855个百分点，仍未过门槛。`continue_gate_passed=false`，`promote=false`。
- 不追加全量训练、三seed或确认评估，不事后降低门槛或挑选历史最佳control。
- 下一步优先在固定Train及已消费Development定位植物task1输出集中：对齐类别级错误、检查本次margin是否学出正确/错图loss区分，并评估是否需要保护已有实体预测的目标。尚未注册或执行新的训练配方，不声称这些机制已证实。
- SOTA尚未达到。本轮证据支持“该固定margin配方在此开发集提高整体指标但损害植物识别”，不能证明视觉grounding已经改善；没有本轮无图/错图生成配对确认。

## 审计与封存

- 两新模块CPU测试54 passed；此前联合回归125 passed。pre-forward独立检查512配对、1523输入hash、164历史paper证据与9保护资产。
- 完成后独立CPU审计重算margin trace、实际LR/顺序、small checkpoint、scorer/bootstrap与门槛；结果AUDIT_PASS。完整基座一致性及视觉tensor哈希属于运行时记录，未声称CPU重放大模型或cache。
- 两臂预测、checkpoint和运行审计共同seal；保留所有注册、失败/退出状态、训练trace及评分文件。
- 正式三seed Test未重跑，旧预测/权重/协议未覆盖，Native400保留且references未读取。
- 本轮托管训练进程正常退出；不干预退出后占用GPU的其他进程，也无后台自动扩训。
- `result.json` SHA256：`edee53a7b467f609513ee3382352d66d89324fdbaa3bbca9aa4882fef83ae865`。
