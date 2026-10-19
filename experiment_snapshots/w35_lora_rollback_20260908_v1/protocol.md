# AgriMoE 低 LR 第 10 步的 LoRA 单角色回退诊断

> 登记/CPU预检日期：2026-09-08（UTC+8）。只使用历史 Train-monitor；新增梯度更新、Development/Test forwards均为0。本实验不是训练，也不自动晋升最终模型。

## 1. 根据历史证据选择这一单变量

[完整监控输出](../w35_complete_monitor_outputs_20260907_v2/report.md)表明低LR10的CE改善未带来任务macro改善；[视觉依赖诊断](../w35_visual_dependence_20260907_v1/report.md)不支持“完全不看图”，并发现range错配反而得分更高。因此本次不盲目加训练步数或全局放大视觉，而检验**保留其他适配更新时，移除本轮LoRA更新会如何改变真实回答**。

本地有界检索包括当前scripts、stage3配置、近期目标及诊断报告；发现过 `scripts/train_uft_r2s_w22j_decoder_conditioning.py` 的LoRA-only signed decoder training，已有输出目录 `outputs/uft_r2s_w22j_decoder_conditioning_v1`。W22J以冻结W22G视觉前缀训练LoRA，父模型、损失和实验操作与本次不同，不能替代本次证据。不宣称穷尽所有历史后证明从未做过。原拟独立Agent只读审查因容量错误未执行；本次历史/快照检查由主Agent本地完成。

**回退已共同训练参数 ≠ 从训练开始就冻结LoRA。** 可能存在角色间共同适应，所以即使出现有益回退，也只是支持另行登记一个冻结LoRA的训练对照，而非证明LoRA是唯一根因。

## 2. 固定比较对象和唯一干预

| 项目 | 注册设置 |
|---|---|
| 对照 | 完整冻结父链 + original_adapter_lr 第10步全部393个适配张量 |
| 回退案例 | 保留第10步其他249张量，仅144个LoRA张量使用同一训练臂第0步值 |
| 父模型比较 | 引用已完成的matched结果，不增加父模型forward，不伪称重新评测 |
| 目标 | 全部332条历史Train-monitor / 22 dataset×task_category组 |
| 输入 | 相同matched缓存visual_tokens、问题、任务语义和其余输入 |
| 解码 | aligned_native；generation96 / short32 / choice4 / numeric16 / range16 tokens |
| 推理预算 | 2固定案例×332=664次样本请求，每案例239次generation、93次candidate-score高层调用 |
| 新增优化器更新 | 0；组合快照明确记source_training_updates=10、new_optimizer_updates=0 |

五角色快照共393个FP32张量、7,217,071参数。LoRA144张量/1,843,200参数；summary20、bridge97、residual36、expert96，共249个非LoRA张量。原第10步393张量中实际数值改变378个，不能把378写成完整快照张量数。本次仅144个LoRA张量相对第10步改变。

第0步来源必须与终态训练result中的snapshots索引、当前源训练配置和父checkpoint一致，不能用名字相似的旧训练恢复文件。GPU构建父链后，除父checkpoint值检查，还必须逐张量证明**第0步393张量与当前构建父模型完全一致**，再加载第10步。

## 3. 运行顺序与泄漏屏障

1. 重放全部已完成输入CPU审计和源快照身份；旧donor计划只作为来源审计重放，不参与本次GPU输入。
2. 完整父链加载并逐值核验，加载第10步全部393张量。所有模块eval、参数requires_grad=False。
3. 对照先跑全部332条；预测文本/候选次序逐条与冻结基线相同，分数绝对误差≤1e-6，否则失败，不继续回退。
4. 仅copy144个第0步LoRA张量；逐值证明组合状态正确，并检查其他参数版本与所有buffers没有变化。保存新组合快照及双来源证明，不覆盖原delta。
5. 回退模型再跑同样全部332条；持续保持冻结状态。所有两个案例的原始JSONL均不含reference。**两案例、全样本完成屏障之后**才读取reference进入计分，无按样本挑权重/策略。
6. 将LoRA恢复为第10步，检查393张量完全复原；此恢复检查不增加模型forward。
7. 原scorer重算指标，对照的完整metrics必须与旧matched结果完全一致；核验配置、源码、源工件、CPU审计未变，释放模型，最后生成completion和工件SHA清单。

这里的API调用数不等于底层model forwards，不能因updates=0写成没有推理。

## 4. 报告与预声明诊断筛选规则

每条generation用tokenF1、其他答案模式用task-correct；先dataset×task_category内平均，再22组等权。不按answer_mode进一步拆组。各模式/数据集/任务差异、错误转移与无标签输出/候选margin敏感性全报，不做角色或尺度搜索，不从局部得分选择输出。

针对**同一低LR10对照**，有利回退信号需同时满足：macro严格提高；short不降；generationF1不降；任一模式下降≤0.02；任一数据集下降≤0.03。**这是是否值得另行考虑冻结LoRA训练的工程筛选，不是独立验证或最终gate**，也不自动触发训练。未通过则不沿本次回退直接晋升或事后修改筛选条件。无论通过与否，另报相对父模型的分数；保留小样本、类别不平衡和共同适应解释。

## 5. 原最终交付要求不变

完整4867条Development/24组，RGB-common4683条另报；macro≥0.42、generationF1≥0.4174573135829538、short≥0.3894736842105263、任一模式相对W28 cross-fitted control下降≤0.02、任一数据集相对该control下降≤0.03。父模型完整加载链包含历史Development开发工件，不能声称全开发历史从未接触Development。本次不读取Test调参。

## 6. 工件身份与资源

- 配置：`../../configs/formal_comparisons/stage3/w35_lora_rollback_gpu2_v1.json`
- 配置SHA：`fac0ddffc4b3a69bf2b0f0b79d52cfcf854f279b5b63bffe7e6f1c51ed3ea75f`
- 第0步SHA：`21ade2a6086e045e05182270ce12d4b44aa706ceafeb73a97a26cca1e53433ae`
- 第10步SHA：`29d90d16f7fdb9ef3167abca99002e42f2abb04c963e4717d3fe0104943200e6`
- 快照索引SHA：`33f683dc23dce71b488bb47ba2f095bf14bb0eb64fc21ddc39b19220e3267100`
- CPU审计SHA：`cabc5d886bccc14bca9deeaaaca94b5a44944f982e5341efd509b64ba1ca118d`
- 组合状态内容摘要：`74822983254679b0a7545d91ef4db6bcf90ffe705f9e3555aba179cb16979b4f`（不是尚未保存的pt文件SHA）

新实现：`scripts/w35_lora_rollback.py`、`scripts/evaluate_w35_lora_rollback.py`；新测试 `tests/test_w35_lora_rollback.py`。共93项相关回归通过（新20项），Ruff/py_compile通过，真实CPU预检通过。旧冻结源码/配置/权重/预测均未修改。

GPU2 UUID `GPU-dbb4587e-0877-e8d9-dd1c-a1745db5d1f0`，allocator45%，启动空闲≥24000MiB且≥ceil(total×.45)+3000MiB。这不是硬隔离；不停止/修改其他任务，单次启动、自有非阻塞锁、不自动重试或扩容。首次GPU启动前尚无新效果指标。

预检完成记录时间：2026-09-08 01:13:00（UTC+8）。

## 运行中补充：只读完成后汇总（2026-09-08 01:25:11，UTC+8）

GPU任务PID2268852已于01:13:00启动，step0与完整父模型逐值核验及step10精确加载通过；此次补充时状态TRAIN_LORA_ROLLBACK_OUTPUTS，案例original_adapter_lr 270/332。科学配置和运行脚本保持原SHA未变。

新增CPU汇总 `scripts/report_w35_lora_rollback.py`，SHA `e929fdecd7230b8c9a644eef539ddd7fc5aa89b1d8f47d017109f720408f1510`；配套7项测试通过，相关回归合计100项通过，Ruff/py_compile通过。预声明筛选规则仍是原配置中的规则，没有消费中途reference/分数后改条件。

CPU等待进程PID2291690，绑定源PID/start-ticks与配置，最长7200秒，源完成后只执行一次报告；源失败/身份变化/超时则退出，不重启GPU、不触发训练。登记 `logs/w35_lora_rollback_gpu2_20260908_v1/postprocess_registration.json`，SHA `bf4bcb64e9c330ce1833d9a84f9df83874191d6c2307c2ac6e408153c07c3766`。它只写analysis.json/report.md/report_completion.json和目标追踪完成追加，不改模型原始结果。此时报告尚未生成，不能写成终态审计通过。

## 终态决策追加（2026-09-08 01:47:51，UTC+8）

本轮正常完成，完整报告见[report.md](report.md)，结论与下一项限制见[decision.md](decision.md)。回退macro0.462686461低于低LR10的0.464915199，generation/short/numeric也下降，原工程筛选未通过，不晋升，不按此证据直接冻结LoRA开训。原始结果和生成报告SHA保持不变。
