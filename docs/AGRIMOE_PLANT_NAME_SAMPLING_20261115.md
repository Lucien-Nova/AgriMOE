# Plant名称频次采样LoRA对照

2026-11-09视觉诊断已完成：CPU_AUDIT_PASS，正确/错图/零视觉Plant micro Token F1为61.44%/42.98%/31.95%，答案平均NLL为0.7286/1.2726/1.2928。视觉信息有用；结合Train名称低频、多词保持问题，优先检验名称采样，尚不能定位唯一误差模块。

此前GPU0/1、GPU5/6草案只做CPU准备，未提交运行注册、未启动GPU、没有训练结果。2026-11-15用户再次要求继续；当前仅GPU5干净，将本轮冻结为新ID `agrimoe_plant_name_sampling_20261115_gpu5_serial_v1`。在GPU5依次运行control、candidate，不占用其他作业的GPU，不扩训练量。初始及每臂启动时均检查无compute apps、空闲至少24000MiB；每worker分配器上限20GiB。每臂最多12小时，controller最多24小时，总预约24 GPU小时，最大并发1，零重试。运行期不得修改scripts/agrimoe/tests源码或冻结注册。

## 单一假设与配对

降低植物识别Train名称的高频优势，可以改善植物识别且保护其他任务。两臂均从已审计13:87 control最终bank出发，SHA256 `db7ae6bd1da101ee4b86ef88f5347e5aaae12ea9ea12309234cdcc5b4ad7ed3e`；原始模型seed20261052，训练顺序seed20261109，仅一组配对，不是独立初始化多seed。原始模型恢复后覆盖完整small bank，并验证完整模型指纹及运行控制。

只训练原语言LoRA（rank16 q_proj/v_proj，3686400参数），视觉、Query-Former、全部投影、残差、MoE、LM base/head冻结。每臂512更新、16384曝光，micro1/accumulation32，fresh AdamW lr1e-5、weight_decay.01、betas(.9,.999)、eps1e-8，clip1；strict-v1 BF16/eval-with-grad。完整答案max256+EOS，原CE和semantic_weight.1保持；辅助项对冻结模块不产生更新。固定最终checkpoint，不按Dev选步数；每256步保存恢复状态，不自动重启。

原11999 CDDM/12000 Plant Train池。每臂2137 CDDM+14247 Plant曝光，沿用约13:87来源比例；任务quota按原Train计数作最大余数取整，smooth调度。植物识别各2375曝光，其他五个Plant任务各2374或2375。两臂source/task位置完全相同，其他任务逐条样本相同、各自task池打乱后循环。

植物识别control均匀有放回采样，candidate逐行权重 `min(4,sqrt(max_train_name_frequency/name_frequency))`，使用相同seed随机数作逆CDF耦合。名称按冻结normalize_vqa_answer归一化，频次仅来自2000条Train；属于字符串采样而非经同义词合并的语义类别平衡。Dev错题、类别和外部Test不参与采样或权重选择。答案只用于Train采样及原监督，不注入自由生成prompt/query/router；原始问题与视觉入口保持。

## 串行验证、预算与评估

每臂完整重放2283条已消费Development；其输出必须逐条等于历史13:87最终输出，完整模型指纹、运行控制、视觉/prompt哈希、strict运行策略均核对后，controller才写该臂baseline_release。串行模式下control完成后启动candidate，因此不会等候尚未启动的peer；candidate独立精确重放同一历史基线，两臂基线再作联合一致性校验。此调度与旧并行方案的双baseline屏障不同，已在运行前注册，旧注册不修改。训练/最终测量全部seal、取得真实退出receipt及联合seal后，CPU审计才评分；审计失败保留证据，不伪造有效成绩。

两臂总1024更新/32768训练forward及backward；9132次生成（两次baseline+两次final，各2283），generation LM forwards<=876672，Stage2总41900。曝光与更新相同，但候选名称/答案长度不同，token/FLOPs不保证相同。原scorer/prompt/min1/max96/greedy/batch1固定；不访问Test/Native或独立确认。

效应门槛：植物识别primary F1较control至少+2pp，Plant整体及overall macro/micro不低于control；所有dataset×task较baseline及control下降均不超过2pp。补充报告Train已见1–20/超过20/未见字符串、单词/多词及名称字符串宏EM；切片是探索性诊断，不替代总体门槛。CDDM疾病诊断包含在逐任务保护中。CPU审计不等于独立GPU重放，重复消费Dev不构成独立确认；无自动晋级、合并、后续训练或SOTA声明。

## 文件与检查

入口：`scripts/agrimoe_plant_name_sampling_v1.py`；执行及审计复用`run_agrimoe_lora_scale_v1.py`和`train_agrimoe_lora_scale_v1.py`。只增加新schema分发、串行调度、有效parent恢复和按实际注册schedule审计；旧实验合同保留。CPU测试涵盖采样边界与配对、长尾曝光、注册漂移拒绝、历史重放、串行子进程交接/首臂失败取消队列、真实退出receipt及短schedule目标审计，并回归旧并行流程。

独立实验分支及stacked Draft PR基于PR43。源代码、注册及控制计划提交后启动；本地保留原始证据，Git只提交代码、配置和聚合摘要/哈希。

135项相关CPU测试通过，Ruff与语法检查通过；真实资产CPU_DATA_CONTRACT_PASS，0模型调用、CUDA未初始化。完整CI、GPU效果和最终审计待运行。

启动命令（本worktree根目录，由本地watcher保存真实controller退出码）：

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 /home/remote/anaconda3/envs/GFM/bin/python -u -m scripts.run_agrimoe_lora_scale_v1 --mode run --config configs/development/agrimoe_plant_name_sampling_20261115_gpu5_serial_v1.json --config-sha256 48fc07019a9bcc7e84b63e0aa520cbff9ad27147ff9011127ad0f7944ff17581
```

## 实际启动

2026-11-15 01:17:25（北京时间）启动，watcher PID2425237，controller PID2425238；control worker PID2434302绑定GPU5，candidate串行排队。源码commit9d1e3ca、控制commit776ef79，PR44：https://github.com/Lucien-Nova/AgriMOE/pull/44。完整parent指纹校验通过，已观测到真实baseline generation进度；当前尚未完成基线或开始参数更新，不是实验完成成绩。启动哈希及进度快照见experiment_results对应launch.json。

## 完成结果

2026-11-16 14:02（北京时间）完成。两臂和controller退出码均为0，联合seal和CPU_AUDIT_PASS通过，但注册门槛未通过，因此保留为负结果，不晋级、不自动追加训练。候选Plant总Token F1为58.9647%，control为59.7429%（-0.78pp）；植物识别任务F1为44.2708%，control为51.0417%（-6.77pp）；CDDM总F1为69.5343%，control为68.6700%（+0.87pp）；overall macro_dataset_task为64.4017%，control为64.3567%，micro为64.1777%，control为64.1459%。

名称切片显示candidate相较control：多词名称EM均17.39%，低频已见名称EM25.00%对11.11%，但高频名称EM50.33%对62.25%、单词名称EM52.74%对61.64%，植物整体因此下降。简单频次加权改善了部分低频字符串，代价是破坏了已学高频名称和任务保护；该配方拒绝。完整聚合指标、门槛、预算和receipt哈希见`experiment_results/agrimoe_plant_name_sampling_20261115_gpu5_serial_v1_result.json`；原始预测与权重未提交。

## 2026-11-16 报告勘误

controller真实receipt记载完成时间为2026-11-15 16:02:46（北京时间），上一节将核对日写成完成日是笔误。上一节59.74%/58.96%、51.04%/44.27%等来自冻结primary指标：generation使用Token F1，short使用task_correct/EM；不能将这些混合primary一概称为Token F1。原分数、门槛与拒绝结论均保持。纯Token F1另见原audit_summary的by_dataset/overall聚合。本轮后续报告同时明确标示primary与纯Token F1，避免混淆。
