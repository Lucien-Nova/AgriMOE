# 当前最佳固定权重的论文实验补全队列

用户于2026-11-17要求先使用当前最好的模型权重完成所有需要的实验。这里依据论文主登记册《实验方案/AgriMoE_论文最终结果表填写模板.md》，冻结一份可审计的最佳可用参数身份，先补齐该固定权重能够完成的测量；不继续SFT、扫参或根据Test更换checkpoint。历史外部模型只复用完成产物。

## 权重选择与证据身份

选择规则只用同一2283条已消费Development：已完成、CPU_AUDIT_PASS、通过原注册的全部效果/保护门槛，再按overall macro primary选最高者。当前胜者为25:75 CDDM/Plant LoRA实验candidate/final.pt，SHA256 `89b9ed76e4d87aaf0652762f3f7c41fc81236c8629a13abeaabc950b940a6f2e`，Dev primary task宏64.3636%、CDDM70.1539%、Plant58.2449%。50:50配方虽有略高总分但未通过保护门槛；11月15/16的两轮续训也未通过，不选择这些权重。13:87 control是Plant保护参考，不将其与25:75按Test表现切换。

完整选择记录在`experiment_results/agrimoe_paper_final_20261117_model_freeze.json`，已于首次读取本轮Test缓存之前提交（86142ec）。原模型seed20261052，一份累积领域训练最佳可用checkpoint；不是重新训练出的三seed，也不属于752-update等预算Track B。正式模型不自动晋级。

所有188743条historical retained记录均按冻结原顺序覆盖：CDDM1168、PlantExpertVQA108865、EarthVQA55893、AgMMU768、AgroMind22049（全部13子任务及多图/框任务）。包含此前小Test先导消费的CDDM/Plant子集；历史外部与其他AgriMoE版本也消费过该retained总体。因此本轮是固定权重完整benchmark评估，不冒充新独立确认。参数/decoder/scorer选择不接收Test反馈；原始问题的正式prompt不重复包装；自由生成的答案与概念监督全部清除，task映射沿用已缓存的无答案规则。

## 固定测量清单与队列

共64个任务、223380次生成、最多21444480次generation LM forwards；Stage2恰好每请求1次。0optimizer updates、0backward、0外部模型新增生成。先运行`dev_correct`全部2283条，要求逐条精确重放所选25:75最终历史输出、完整模型指纹、plain runtime和输入hash匹配；只有此项seal、真实exit0及CPU证据审计通过后，才启动其他任务。

- 完整五数据集：48个固定连续分片，互斥覆盖188743条，无抽样/跳题/补零；最终完整集合前不发布模型比较主表。
- Development15条件，每条件2283条：correct、zero_visual、wrong_visual、no_prefix、no_residual、dense_only、mask0/1/2/3、random_router、fixed_pair、swap01、feature_noise、feature_mask。
- wrong_visual按同dataset×原task、sample_id稳定顺序和视觉hash构造一对一derangement，不按答案/实体选择；只替换视觉payload，保留receiver问题和语义元数据。
- no_prefix使用原`without_visual_prefix`；no_residual在已存在cached residual输出处返回原prefix，保留计算但移除数值贡献；dense_only/单专家mask使用原zero_specialist_routes，保持baseline Top-k assignment并将选定残差贡献置零；random_router使用原随机控制；fixed_pair强制(0,1)等权Top2，**不是全专家均匀路由**；swap01临时交换E0/E1模块身份并恢复。推理干预不等于重训Dense/架构消融，0语义scale时不能宣称检验了新的语义路由能力。
- feature_noise为缓存tokens的0.1×样本标准差高斯噪声；feature_mask按固定seed将25%token行置零。它们不是原图像素遮挡/天气噪声试验，也不是MSI/HSI缺模态泛化验证。
- 效率：Dev中按dataset×task比例和身份hash预选128条，8次warmup+3次完整重复=392生成。无量化、BF16/math SDP、batch1/min1/max96/greedy。测e2e、prefill CUDA events、decode速度、峰值显存、总参数。最后一个warmup另用torch.profiler统计支持算子的FLOPs，明确不是完整模型总FLOPs，测量重复不带profiler；不据单模型数字声称外部效率优势。

两种source训练、已选模型、LoRA/残差/桥接等权重都保持冻结。所有干预必须恢复控制和模块身份，最终完整参数指纹相同；实际生成请求数与LM调用数逐条记录、流式持久化。每任务完成后保存真实退出receipt，CPU校验封存及输入/trace/运行时；失败立即停止自身peer、保留部分证据，不重试或自动扩预算。

## GPU资源与启动

设备池为本机GPU0–7的8个固定UUID，见配置；最多同时3个独立单GPU任务，只选择启动时无其他compute apps、空闲>=24000MiB的卡，每worker allocator上限20GiB。controller和worker首次CUDA前都检查；不终止或迁移其他用户进程，不以UTL=0推断空卡。设备空出后自动接续本轮已注册任务，先导完整Dev重放前不占用多张卡等待。

任务工作量固定，每任务最多48小时，全campaign最多14天，总worker-wall上限400GPU小时（CPU准备及最终CPU评分另计）。这些是停止上限，不是预估耗时或保证；所有失败/中断与实际消耗均留档。完成或失败后不启动下一轮训练。原始大文件/模型/逐条预测留在本地，Git只保存脚本、注册、汇总及哈希。

入口：`scripts/agrimoe_paper_campaign_v1.py`，聚合：`scripts/aggregate_agrimoe_paper_campaign_v1.py`。新分支/stacked Draft PR基于PR45，保持所有旧worktree和注册原件。源代码/注册/控制计划必须提交，相关CPU检查和真实资产准备通过、PR创建后才首次GPU执行。固定旧cache/hash、外部summary/预测hash、BERT/WordNet资源，离线运行，不新增联网依赖或下载。

## 评分、统计与产物

沿用冻结`formal_vlm.py`统一解析：CDDM诊断生成TokenF1；Plant任务宏TokenF1（同时报告short严格EM）；Earth/AgroMind按原task宏task_correct，AgMMU样本微选项ACC，框任务单列mIoU/Acc@.5。按dataset/task/mode输出，生成补充BLEU4、METEOR、CIDEr-D、CPU冻结BERTScore；同一份预测一次性计分。原primary（generation TokenF1/short task_correct）与纯TokenF1分别标示。

复用9种外部模型共17份已完成运行（含三seed与单seed，按原轨道分组）。保持原外部分数文件完全不变；核验共同复合身份、重新得到的行级F1与冻结summary一致后才做配对统计。按task分层、相同缓存视觉身份为cluster的10000次bootstrap、Holm校正；AgMMU使用micro权重，其余按原任务宏。区间只代表同cohort匹配观测差异，不能代替训练seed变异、等预算架构结论或SOTA证明。

Dev干预给出同图聚类配对统计，低频/多词/未见名称切片；这些仍为已消费Dev探索证据，不把切片改善替代主任务成绩。人工错误归因和可部署概率校准不从单次文本生成自动伪造。

每job本地保存private_predictions.jsonl、setup/runtime/seal/receipt/audit。全部64job真实退出、联合seal后才生成完整audit_summary.json、paper_tables.md和最终scalar证据。CPU证据审计不等于独立GPU重放；失败不发布部分结果冒充完整表。controller完成/失败由独立watcher保存真实exit code。

## 对论文总表的覆盖与剩余边界

|表格|本轮动作|完成判据/保留边界|
|---|---|---|
|M1、S17、S18|固定数据量/manifest、checkpoint/训练谱系、参数/预算、消费记录与失败账本|复用已审计边界，未新增完整感知污染认证|
|M2、M3、M6旧表、M7、S1/2/4/5/6|复用已完成Stage1/2/3及光谱历史证据|保持原checkpoint和split，保留负结果|
|M4、M5、M8、S7/9/10/11|本轮五数据集完整188743、模式/子任务/框与生成指标，对照完成外部表|仅填best-available单checkpoint/跨数据集比较；严格等预算三seed格继续单列|
|M9|固定cohort效率、显存、参数、支持算子FLOPs|不冒称完整FLOPs或外部同硬件对照|
|M10、S16|匹配全cohort外部与Dev干预的cluster bootstrap/Holm、source/hash审计|单checkpoint无训练seed方差，外部轨道分组|
|S12|正确/零视觉/错图/no-prefix|全部2283Dev，同图配对，明确prefix删除语义|
|S13、S19部分|残差移除、MoE残差移除、单专家、随机/固定对路由、专家交换|推理干预，非重训架构表A0–A7|
|S14部分|缓存视觉特征噪声与mask|不替代像素噪声/多光谱/时间缺帧|
|S15部分|任务错误率、严格EM、长尾/多词切片|人工事实错误分型/概率校准仍未执行|
|S3|Stage1检索/线性探针仍需独立Train拟合协议及资产|不能由当前VQA分数代填|
|M4/M6/M8严格三seed、S19重训|需要配方冻结后的独立训练seed和同预算架构训练|单固定权重无法生成这些实验，未混入本轮|
|S20|农业专家人工评价|需要真实专家，不能由agent自动生成评级|

本轮目标是先完成所有已定义的固定权重测量，并在登记册中把历史、当前、缺失三类证据准确闭环。未完成项目明确保留，不把64个推理任务完成等同整篇论文所有独立训练/人工证据完成。

## 启动前验证

145项相关CPU测试通过（含49项新队列/注册/干预/封存/调度检查），Ruff/语法/diff通过。原评分器依赖相对资源路径的测试在原资产cwd运行，并将新worktree放在Python导入首位；未修改原评分器或测试口径。真实全量准备CPU_PREPARE_PASS：188743Test、2283Dev、64job/223380生成，0模型调用、CUDA未初始化；Dev输入hash匹配历史父模型。完整CI、GPU重放与最终审计待执行。

当前设备池全部有其他compute apps，注册允许controller无显存等待，任何卡满足干净启动门槛再自动开始；不以利用率0判断空卡，不改变共享政策抢跑。启动命令（本worktree根，由独立watcher保存真实controller退出码）：

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 /home/remote/anaconda3/envs/GFM/bin/python -u -m scripts.agrimoe_paper_campaign_v1 --mode run --config configs/development/agrimoe_paper_final_20261117_v1.json --config-sha256 318ce9bbabbbde797402b4f3d295aa3f2c8248c73d9abb6c87ac986d3f2453f1
```

## 实际启动与核验

145项相关CPU测试通过，Ruff、语法、diff及真实CPU准备/最终CPU_PREFLIGHT_PASS通过；完整188743retained+2283Dev元数据/输入哈希/64job账本已固定，0准备阶段模型调用，CUDA未初始化。运行代码commit2cd9f3a，控制计划commit40f53f9，选择记录先于Test读取提交86142ec。PR46：https://github.com/Lucien-Nova/AgriMOE/pull/46 。

北京时间2026-11-17 21:18:06启动watcher PID1203000/controller PID1203006。初次核验status=WAITING_FOR_CLEAN_GPU，64pending、0completed、0GPU worker；控制器不占GPU显存，卡满足空闲门槛后自动启动历史Dev重放，验证通过后才接续全部注册测量。启动不是完成成绩，尚无本轮Test指标。实际配置/源码/plan/watcher/prepared SHA及进度快照见experiment_results对应launch.json；完整CI和最终审计待执行。

## v1真实失败（2026-11-18核验）

Dev正确图像2283条精确重放完成并通过封存审计。随后efficiency在第一次warmup生成后因`All LM calls timed`退出1：PEFT.generate委托base LM，外层forward计时钩子未覆盖实际路径。test_00/01在加载阶段按失败策略被取消，尚无Test生成结果；其GPU加载用时仍计费。controller于2026-11-18 00:56:35退出1。旧progress停在RUNNING已单独归档，运行状态纠正为FAILED；所有原失败/seal/receipt保留。完整预算和哈希见experiment_results对应failure.json。需要新注册恢复，不能在本目录重试或改写原封存。
