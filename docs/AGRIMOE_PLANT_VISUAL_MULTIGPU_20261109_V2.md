# Plant五卡、六任务零更新视觉诊断 v2

用户允许多用空卡。最终设备复查发现GPU0出现其他用户的新进程，因此改用GPU1、2、3、4、6五张干净空卡，不共享GPU0/5/7。六卡v1草案和CPU setup证据保留在Git及本地，模型执行为0；v2是新的关闭注册与唯一输出目录，不覆盖历史实验。

注册：`configs/development/agrimoe_plant_visual_multigpu_20261109_v2.json`。
入口：`scripts/agrimoe_plant_visual_probe_v1.py`。
用户于2026-11-09明确回复“可以，你直接挂上就行，不需要经过我的同意”，本次五卡、20GiB/卡、每worker/controller最多7200秒、总计10 GPU小时预算已批准。当前`execution_enabled=true`、`approved_by_user=true`；授权写入新注册和控制计划，在本轮约定范围内不重复确认。

## 固定数据、模型和并行分组

parent为已审计25:75实验的**13:87 control最终checkpoint**，模型源seed20261052，仍属探索性起点，不是正式晋级。加载原parent再精确恢复control small bank；完整模型指纹和运行控制必须匹配源final runtime。核验源注册/审计、外层与control measurement seals及bank SHA。

只测原2283条Development内全部1157条Plant；初始化检查要读取原Train/Dev缓存及历史Train pack，但不新增数据、不拟合分类器、不做任何训练，不访问Test/Native逐条数据。保留六类任务各自统计，将任务0与1放到同一个worker顺序执行，其余四类各占一个worker。

|worker shard|GPU index|原任务|行数|
|---|---:|---|---:|
|0|1|综合描述0＋植物识别1|386|
|1|2|健康/存在判断2|190|
|2|3|疾病识别3|196|
|3|4|详细验证/视觉属性4|192|
|4|6|因果/反事实推理5|193|

五个UUID与task_groups均固定在新注册，CPU单测检查分区不遗漏/重复。启动和worker首次CUDA初始化前重新检查UUID、无compute apps、空闲至少24000MiB；每worker分配器上限20GiB，不干预其他用户任务，不自动换卡。

## 固定测量与审计

- 每条receiver均跑correct、zero_visual、wrong_visual，保持同一问题、prompt、scorer、greedy/min1/max96/batch1。correct逐条精确复现源control最终预测；**五个worker的所有correct baseline都封存通过后**，全局屏障才释放zero/wrong阶段。
- wrong donor在同一原任务内按sample ID排序，选令所有视觉hash都不同的最小循环位移，形成一对一置换。只用身份、任务元数据和视觉hash，不按答案、实体或预测选donor。receiver语义/问题text embedding/问题/答案保持原样，仅换donor视觉tokens与对应modality/token types/wavelengths。zero仅归零tokens，保留槽与元数据。
- 自由生成走原label-blind清理，答案为`__INFERENCE_ONLY__`。另做teacher-forced完整原答案CE，max256token+EOS，只有测量目标使用reference；零回传，不把答案用于自由生成。保存实际causal target hash，CPU用原tokenizer重建；校验生成与NLL的prompt/视觉一致。
- 维持strict-v1 BF16/math SDP、严格determinism、关闭TF32/flash/memory-efficient SDP、router noise0和源运行控制。原显式MoE语义scales仍为0，不加入视觉路由新因素。全模型和runtime前后指纹必须一致。
- 汇总每条件及原六任务的Token F1、严格正确率等原scorer指标与answer NLL；NLL按每条token平均CE再做样本平均，不能混称全语料token加权loss。汇总排除per_sample字段，原始数据/预测/reference/权重只留本地。
- 每个worker先seal全部条件预测/NLL、trace和runtime；controller记录真实exit code/耗时并联合seal后CPU评分。独立重建donor、身份/顺序、视觉、prompt/target hash、exact replay、forward计数和状态指纹；这是CPU证据审计，不是完整GPU replay。

## 精确预算与停止条件

|项目|固定数/上限|
|---|---:|
|optimizer updates / backwards|0 / 0|
|自由生成请求|3471|
|teacher LM sample forwards|3471|
|generation LM sample forwards|333216|
|Stage2 sample forwards|6942|
|每worker / controller wall deadline|7200秒 /7200秒|
|五卡总预约|36000 GPU秒＝10 GPU小时|
|自动重试、自动后续训练|0、无|

worker wall计时包含加载、baseline、屏障等待、测量、封存；启动前CPU预检及worker退出后的CPU审计不占GPU预算。任何correct replay不一致、worker非零/缺seal、非有限NLL、配置/源码/参数/控制/预算漂移或超时均停止。仅终止controller自己启动的进程组，保留失败日志、部分trace/进度和退出证据，不评分/重试，不扩大预算或换设备。

输出必须新建`outputs/agrimoe_plant_visual_multigpu_20261109_v2`；CPU setup另存`outputs/agrimoe_plant_visual_multigpu_20261109_setup_v2`，不是模型结果。v1预约未被执行，不作为已消耗资源或新的模型结果。

## 验证、启用与后续

73项相关CPU测试通过（新增32项），含五worker覆盖六任务、分区漂移拒绝、关闭状态、scope/device/budget/decoding漂移、无答案donor、同图拒绝、receiver语义保持、seal路径/内容、真实request预算、汇总脱敏与非有限拒绝、真实子进程隔离清理和部分启动失败留档。Ruff、语法、diff检查通过；真实资产preflight核对1157条、原六任务及五worker分区，CUDA未初始化。初始v1的Python3.9测试注解和错误测试文件名已修正并有通过记录；没有GPU或完整CI结果。

CPU预检命令（本worktree根）：

```bash
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 /home/remote/anaconda3/envs/GFM/bin/python -m scripts.agrimoe_plant_visual_probe_v1 --mode preflight --config configs/development/agrimoe_plant_visual_multigpu_20261109_v2.json
```

启用注册、匹配控制计划及approved_run_plans提交后，运行时记录两个仓库commit和config/plan/source SHA，再使用同入口的`--mode run`。关闭状态拒绝分支继续由合成CPU测试覆盖；旧v1注册不能传入当前v2入口，复现v1代码需checkout其commit `f4aa556`。

诊断不设模型晋级门槛，也不自动启动训练。正确图相对错/零图有优势支持利用视觉，但不能证明编码器充分；差异弱也不能唯一定位Query压缩或LM对齐，需另注册表示诊断。已消费Dev不是独立确认或SOTA证据。

后续如仍优先LoRA类内采样，可注册三组固定训练顺序seed20261109/20261110/20261111的control/candidate对照；最多六worker依实际空卡分批安排。共享原模型seed20261052，不能称三种独立模型初始化。训练曝光/更新/采样权重/gate和GPU预算另注册；当前不实现、不授权、不自动接续该训练阶段。
