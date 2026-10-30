# 当前 candidate 的小 Test：完整 CDDM + 等量 Plant

用户于2026-10-30指定：只运行自己的固定模型；完整CDDM正式Test1168条，
PlantExpertVQA正式Test固定抽取1168条，共2336次生成。
外部模型不加载、不生成、不重新评分，完整历史分数保持不动。
GPU5/6/7获用户授权；根据启动前余量选择GPU5，20GiB分配上限，
启动空闲至少24000MiB，单worker，最多24小时，零自动重试。

## 固定模型与样本

- 固定seed20261053的最终candidate，复用PR27已验证的恢复与历史初始化指纹检查；
  不按Test选择checkpoint，不训练、不自动进入SFT/DPO/GRPO。
- 固定min_new_tokens1、greedy、max_new_tokens96、batch1。2336个Stage2请求，
  最多224256个LM forward，optimizer updates/backwards均为0。
- Plant按原九类task_category比例用最大余数法分配名额，固定抽样seed20261030，
  依dataset/split/question_id的SHA排序取样；选择不读取答案或模型预测。
- 完整CDDM保留原顺序；固定Plant样本保留原缓存顺序。
- 复用已校验的原正式Test视觉缓存与原question-only六任务映射。
  输入清除概念监督并将答案替换为inference-only哨兵；缓存prompt直接使用，避免二次包装。
- 预处理CPU可内存映射原缓存，运行与评分只使用新建的2336条私有缓存。
  cache为PyTorch对象容器，加载会反序列化其元数据；只按公开身份/任务字段选择样本，
  未选样本答案不用于选择、输入、评分或导出。

## 输出与比较

独立输出`outputs/agrimoe_test_pilot_20261030_v1`；prepare先固定名单和资产seal，
run launcher记录已提交源码与控制计划；worker记录实际请求、冻结指纹及measurement seal；
真实exit0/receipt之后CPU audit才用原formal_vlm scorer评分。
结果按数据集列Token F1/任务正确率，并直接列出各外部模型的完整分数和参考差值。
本轮只把粗对照表中我们自己的Development参考行替换成新的Test行，旧证据不覆盖。

CDDM与外部模型使用同一完整1168条正式cohort；Plant为1168条比例子集，外部为108865条完整Test。
Plant差值是描述性参考，不输出伪配对置信区间，也不当作正式同样本胜负或SOTA结论。
该Test历史上已有模型消费，不称作新的独立确认；不利用Test结果选择prompt、模型或训练目标。
原始样本、逐条预测、reference和权重仅保存在本地ignored outputs。

## 命令

在本分支worktree根运行模块`scripts.evaluate_agrimoe_test_pilot_v1`，
注册`configs/development/agrimoe_test_pilot_20261030_v1.json`；
模式`validate`、`prepare`（CPU）、`run`（授权GPU）、`worker`（仅launcher）、`audit`（CPU）。
每次显式传入注册SHA、asset-root；run还需GPU UUID。
成功run后自动audit，失败留档不重试，完成停止，不合并PR或扩大样本。

CPU检查：63项相关测试通过（12项小Test测试、51项解码回归），14条既有依赖warning；
Ruff与py_compile通过。真实缓存与资产prepare结果在PR执行状态记录，完整CI不冒称通过。


## 运行结果（2026-10-30）

GPU5于11:45:43启动，约13:07:31（Asia/Shanghai）结束，实际4908.29秒
（1小时21分48秒）。2336次生成/Stage2 forwards、54338次LM forwards，零更新/反向。
worker exit0、联合seal、实际completion receipt及CPU audit均通过；收尾复核hash一致。

| 模型 | CDDM Token F1 | PlantExpertVQA Token F1 |
|---|---:|---:|
| RSGPT | 92.93% | 57.86% |
| GeoChat-7B | 85.98% | 49.17% |
| SkySenseGPT-7B | 85.85% | 49.46% |
| AgriChat-7B | 88.05% | 45.52% |
| SkyEyeGPT | 55.15% | 24.01% |
| 本次固定candidate seed20261053，min1 | **82.25%** | **35.41%** |

本模型与外部完整成绩的数值差（百分点）：

| 相对模型 | CDDM | PlantExpertVQA |
|---|---:|---:|
| RSGPT | -10.67 | -22.45 |
| GeoChat-7B | -3.73 | -13.76 |
| SkySenseGPT-7B | -3.60 | -14.05 |
| AgriChat-7B | -5.80 | -10.11 |
| SkyEyeGPT | +27.10 | +11.40 |

本模型CDDM exact/task-correct为50.51%；Plant子集为8.13%，Plant macro-task F1为42.61%。
表格使用micro Token F1，与外部已完成正式报告字段一致；不混入此前混合primary分数。
CDDM为完全相同的1168条正式Test；Plant为1168条比例子集，外部为108865条完整Test，
后者差值仅为描述性参考。只报告单个预先固定seed，不代表三seed Test均值。

本结果将此前粗对照中的Development参考行替换为实际Test行，原Development与历史结果保留。
CDDM82.25%不能与此前六训练任务混合平均70.43%当作同一项指标比较；
Plant35.41%也不能把Development参考45.12%的差直接解释成同cohort退化。
此次未追平RSGPT/GeoChat/SkySenseGPT/AgriChat的表内分数，不宣称SOTA，未追加训练或选模。

聚合产物及hash：`experiment_results/agrimoe_test_pilot_20261030_v1_result.json`。
逐样本预测与reference继续仅留在ignored outputs；外部模型成绩未修改。
