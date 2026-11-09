# Plant四卡、六任务零更新诊断 v3

用户已批准直接启动、无需在既定范围内重复确认。v2控制器于2026-11-09 16:09:24（Asia/Shanghai）启动，但CPU资产校验期间GPU1出现其他作业，随后严格资源预检拒绝：未创建GPU worker、0模型forward、0更新、0 GPU用时，没有实验分数。控制器原日志及新failure记录保留；最初detached launcher未保存可观测return code，失败摘要将其留null，不能假称取得真实exit code。

新v3只使用仍干净且原授权集合内的GPU2、3、4、6，分配器20GiB/卡，每worker/controller最多7200秒，总预约28800 GPU秒（8 GPU小时），低于本轮已批准的10 GPU小时总上限。v2未消费GPU预算；这是独立新注册/新输出，不重跑v2或覆盖失败。后续如设备再次不满足条件，失败留档，绝不共享其他用户的卡。

为了保留v2的哈希固定入口，新增版本化`scripts/agrimoe_plant_visual_probe_v2.py`与对应测试；v2入口保持原样。算法/模型/数据/prompt/scorer/生成/损失/视觉干预和审计合同均沿用v2，唯一研究外的变化为GPU绑定和worker任务分组。source SHA含两版代码，运行时记录实际提交。

|worker|GPU index|原Plant任务|行数|
|---|---:|---|---:|
|0|2|综合描述0＋植物识别1|386|
|1|3|健康/存在判断2＋疾病识别3|386|
|2|4|详细验证/视觉属性4|192|
|3|6|因果/反事实推理5|193|

所有1157条原Plant Development仍每条执行correct/zero/wrong三条件，共3471次自由生成和3471次原答案NLL测量，Stage2 forwards固定6942、generation LM forwards最多333216；零参数更新、零backward、零自动重试/后续训练。父模型仍为13:87 control最终bank，完整指纹及运行控制须匹配源封存产物。Train只用于既有资产初始化校验，不访问Test/Native逐条数据。

错图donor在原六任务内按身份/视觉hash确定一对一derangement，不按答案选donor，receiver文本/语义不变；全部四worker的correct先精确重放已有预测并seal，才释放zero/wrong。保留实际请求计数、生成/NLL输入一致性、tokenizer target/prompt hash、冻结指纹和strict-v1检查。全部预测/trace/runtime联合seal后才CPU评分；这是证据审计，不是独立GPU replay或独立确认，不自动晋级或声称SOTA。细节沿用v2说明。

注册：`configs/development/agrimoe_plant_visual_multigpu_20261109_v3.json`。
独立输出：`outputs/agrimoe_plant_visual_multigpu_20261109_v3`。
控制器日志：`logs/agrimoe_plant_visual_multigpu_20261109_v3_controller.log`。
外层启动watcher保留控制器真实return code，worker真实return code仍由原controller保存；不把“进程存在”当作开始测量。

105项相关CPU测试通过（当前32项、v2旧入口32项、其余视觉/target回归41项）；Ruff和真实资产CPU预检通过。完整CI和GPU结果不预填。

启动命令（本worktree根）：

```bash
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 /home/remote/anaconda3/envs/GFM/bin/python -u -m scripts.agrimoe_plant_visual_probe_v2 --mode run --config configs/development/agrimoe_plant_visual_multigpu_20261109_v3.json
```

源码、启用注册、控制计划均提交后运行；启动及worker首次CUDA初始化前检查绑定UUID、无compute apps、空闲至少24000MiB。信号、失败和超时只清理controller自身进程组。保留所有失败，不自动追加训练、改卡或重试。运行状态与实际进度另见launch/result汇总。

## 实际启动

北京时间2026-11-09 16:19:58启动controller，PID635296；watcher PID635290。
worker PID639961/639962/639963/639964分别绑定GPU2/3/4/6，已完成模型加载并出现真实correct生成/NLL进度。
本次GPU源码commit `7b01b83`、控制commit `f22bde3`；实际注册/源码/plan/watcher SHA、进度快照见
`experiment_results/agrimoe_plant_visual_multigpu_20261109_v3_launch.json`。这是运行中记录，非完成成绩或审计通过。

## 完成结果

2026-11-09 17:45:55（北京时间）完成，controller exit0，四worker receipt及联合seal核验通过，CPU_AUDIT_PASS。耗时5156.88秒。正确/错图/零视觉的Plant micro Token F1分别61.44%/42.98%/31.95%，平均答案NLL分别0.7286/1.2726/1.2928。共3471次生成、3471次teacher forwards、6942次Stage2、98195次generation LM forwards，0更新。逐任务汇总及哈希见experiment_results对应result.json。视觉信息有用，但不能据此认定视觉编码器充分或唯一定位误差。下一步单独注册LoRA-only Train名称频次采样对照，不晋级模型。
