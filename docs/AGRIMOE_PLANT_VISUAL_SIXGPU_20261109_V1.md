# Plant六卡零更新视觉诊断：关闭状态注册

**已由五卡v2草案替代，未运行。** GPU0在最终复查中出现新任务；v1配置和setup证据保留，匹配入口源码见commit `f4aa556`，当前入口仅接受新v2注册。新说明见`AGRIMOE_PLANT_VISUAL_MULTIGPU_20261109_V2.md`。

用户允许多用空卡。本轮将同一个视觉诊断按六个Plant任务并行分片，先明确当前checkpoint是否有效利用图像；后续三组LoRA训练顺序重复实验是条件性建议，不会由本入口自动启动。新分支依赖Draft PR #42，历史源码、注册、checkpoint和成绩均保持原样。

注册：`configs/development/agrimoe_plant_visual_sixgpu_20261109_v1.json`。
入口：`scripts/agrimoe_plant_visual_probe_v1.py`。
当前`execution_enabled=false`、`approved_by_user=false`。用户允许增加用卡，但尚未确认本次新增的精确12 GPU小时预算；按控制仓库`program.md`第5节，预算确认前只实现和CPU检查，不执行模型。

## 固定数据、parent与比较

parent为已完成25:75实验的**13:87 control最终checkpoint**，对应源seed20261052，探索性起点，不是正式模型晋级。加载原审计parent后精确恢复control small bank；完整模型指纹、运行控制必须匹配源control final runtime。源外层/内部measurement seals、checkpoint、注册及审计SHA都核验。

只测原2283条Development中的全部1157条Plant，按已有内部task_id=0..5分片。初始化要读取原Train/Dev缓存及历史Train pack；不新增Train样本、不拟合分类器、不做任何训练，不访问Test/Native逐条数据。

|分片|GPU index|任务|行数|
|---|---:|---|---:|
|0|0|综合描述|194|
|1|1|植物识别|192|
|2|2|健康/存在判断|190|
|3|3|疾病识别|196|
|4|4|详细验证/视觉属性|192|
|5|6|因果/反事实推理|193|

实际GPU UUID固定在注册。2026-11-09预检时这六卡均无compute apps、约45474MiB空闲；GPU5/7有其他任务。启动及worker首次CUDA初始化前重新检查注册UUID、无compute apps、空闲至少24000MiB；每worker分配器上限20GiB，不干预其他任务，不在运行中换卡。

每个分片按correct、zero_visual、wrong_visual顺序使用完全相同的receiver样本。correct必须逐条精确重放源control最终预测；六个分片都封存baseline后，controller才释放zero/wrong阶段。任一不一致整轮停止、不降低门槛。

wrong donor在同任务内按sample ID排序，选能令所有精确视觉hash均不同的最小循环位移，形成一对一置换。只使用身份、task元数据和视觉hash，不使用答案/实体类别/错误结果选donor；问题、语义、答案、问题text embedding保留receiver，视觉tokens/modality/token types/wavelengths来自donor。zero只归零tokens、保留槽和其他元数据。原Question/Concept真值清理及label-blind生成仍走既有入口；不把去掉prefix当作模型级text-only。

## 测量与解释

每条每条件分别执行一次自由生成和一次完整答案teacher-forced CE测量。生成只接收`__INFERENCE_ONLY__`占位答案，greedy/min1/max96/batch1、prompt/scorer不变；teacher测量以原完整答案最多256token+EOS作目标，不回传、也不把该答案传入自由生成。两种测量核对相同prompt及视觉payload，保存实际causal target hash供CPU tokenizer重建。

保持strict-v1：BF16、deterministic algorithms严格开启、math SDP、TF32/flash/memory-efficient SDP关闭，router noise0、其他路由/容量/辅助设置与源parent一致。原MoE语义scale仍为0，不引入视觉语义路由新因素。

汇总输出每条件micro/per-task Token F1、严格正确率等原scorer指标，以及样本平均answer NLL和逐任务NLL。NLL是每条原答案token平均CE再按样本平均，**不与全语料token加权loss混称**。生成指标、NLL方向与图像敏感性一起解释；无训练/晋级/SOTA gate，也不按某个正向数字自动选择下一模块。

正确图优于错/零图，支持模型利用视觉，但不能证明编码器充分。若差异弱，也不能仅凭此在Query压缩与LM对齐间定位；需要另注册冻结特征/表示诊断。已消费Dev仅作探索，不是独立确认。

## 精确预算与失败证据

|项目|全轮上限/固定数|
|---|---:|
|optimizer updates / backwards|0 / 0|
|自由生成请求|3471|
|teacher LM sample forwards|3471|
|generation LM sample forwards|333216|
|Stage2 sample forwards|6942|
|每worker、controller wall deadline|7200秒|
|六卡总预约|43200 GPU秒＝12 GPU小时|
|自动重试、自动后续训练|0、无|

wall计时从创建/启动本轮worker前开始，包括加载、baseline、屏障等待、测量和封存；启动前CPU预检不占GPU。worker已退出后CPU审计不再占GPU。任一worker非零、没有seal、超时、配置/代码/参数/执行策略漂移均停止；controller只终止自身启动的进程组。失败保留日志、进度、部分trace、退出码和failure记录，不评分、不重试。

所有六分片的条件预测/NLL、实际请求trace、runtime先分别seal；controller保留各进程真实receipt，再联合seal后CPU audit。CPU独立重建donor、row顺序、视觉内容、原始target token hash及prompt hash；复核exact replay、实际forward预算、全模型及runtime指纹。该审计核对证据，不是完整GPU replay。原始QA、预测、reference和weights只留本地，不进Git；汇总排除scorer的per_sample字段。

## CPU验证与执行入口

71项相关CPU测试通过（新增30项），覆盖关闭状态拒绝启动、范围/设备/预算/解码漂移、无答案donor与同图拒绝、receiver语义保持、seal内容及路径、实际请求计数、汇总不含原文、非有限NLL、真实子进程隔离终止、部分启动失败保留证据。Ruff通过；真实资产preflight覆盖全部1157行及六个分片，CUDA未初始化。一次初始测试collection因Python3.9注解问题失败后修正；一次回归命令使用了错误测试文件名，检索后修正。尚无GPU运行/完整CI/性能结果。

在本worktree根目录执行CPU预检：

```bash
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 /home/remote/anaconda3/envs/GFM/bin/python -m scripts.agrimoe_plant_visual_probe_v1 --mode preflight --config configs/development/agrimoe_plant_visual_sixgpu_20261109_v1.json
```

预算获确认后，须新提交启用注册/控制计划并加入approved_run_plans，记录两个仓库commit及config/plan/source SHA。执行入口为同命令的`--mode run`；当前关闭状态会在资产/GPU访问前拒绝。运行输出必须新建`outputs/agrimoe_plant_visual_sixgpu_20261109_v1`，已存在即拒绝。CPU setup输出另存`outputs/agrimoe_plant_visual_sixgpu_20261109_setup_v1`，不冒充模型结果。

## 后续用卡建议，当前不执行

若视觉诊断复核后仍优先类内采样，建议GPU0/1、2/3、4/6分别承载一个固定训练顺序seed的LoRA control/candidate，共3对6个worker。两臂同parent/预算/source-task位置，只改Plant植物识别任务内的Train答案频次采样，保留13:87来源比例及其他任务回放。固定顺序seed20261109/20261110/20261111，不按结果选seed；共享原模型seed20261052，不能称三种独立模型初始化。具体曝光/更新/采样权重/gate另注册，当前没有训练runner或训练预算授权。
