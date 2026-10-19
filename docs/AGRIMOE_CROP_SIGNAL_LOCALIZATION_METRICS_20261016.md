# AgriMoE：视觉迁移与视觉—语言断层定位实测（2026-10-16）

## 一页结论

本轮完成迁移源追溯、分层表示/物种词诊断、同权重MoE残差旁路。两次GPU任务退出0、CPU审计均AUDIT_PASS；没有训练、没有SFT，也没有宣称已修复模型。

**当前最突出的断层位于“有类别信息的视觉前缀 → Qwen/MoE的物种答案决策”，不是已证实的视觉编码器完全失效、Query-Former完全丢失信息或MoE单独破坏。**
这是当前调优参数库、固定小批Train诊断的定位结论；不是唯一根因证明，也不改写正式三seed Test结论。

## 1. 迁移来源与配对：80/80通过

- 固定64Train+16Train内probe，来自两个Train manifests，图像路径存在、sample/pair/image身份、原question/answer精确匹配，共80通过0失败。
- probe不参与上一轮新更新，但并非parent未见或独立确认样本。未读取Dev/Test样本做本轮选样。
- 核验未发现RGB通道或wavelength顺序迁移错误；实际DOFA stage1本就没有ImageNet mean/std，因此不存在已发现的“漏加该Normalize”。
- Stage1 RGB训练实际来自BigEarthNet遥感派生RGB（B04/B03/B02，反射率/10000并clamp），当前缓存来自叶片等自然RGB（/255）；RGB wavelength均为(0.665,0.560,0.490)µm，但数据域、初始resize流程不同。
- **重构好不等于物种可辨别。** 此处确认了域差异，没有把域差异当成实现bug。
- **未完成像素历史字节一致性或Stage1重新编码与缓存数值一致性。** 来源/hash/配对通过不等于已bit-exact重提取。
- 生产链：`build_agrimoe_track_b_cache.py::_load_rgb/_build_visual_tokenizer/_encode_group`；缓存为DOFA空间tokens经Stage1 alignment projector后的256维特征，input_visual不是原始768维DOFA输出。
- 源追溯CPU脚本、逐行checks和预处理依据位于 `outputs/agrimoe_transfer_trace_20261016_v1/`。

## 2. 同图分层类别可读出性

固定64Train按source拟合余弦最近类中心（每source8类、每类4Train）；在同一16probe（每source8条）上读出。所有层只取有效token均值。
这是极小样本的简单读出，不是正式分类器或图像理解准确率；读出弱也不能证明信息完全不存在。

| 参数库/来源 | 缓存input_visual | Projector | Query-Former | Query输出投影 | Decoder视觉前缀 |
|---|---:|---:|---:|---:|---:|
| parent/cddm | 87.5% (7/8) | 87.5% (7/8) | 75.0% (6/8) | 87.5% (7/8) | 87.5% (7/8) |
| parent/plantexpertvqa | 37.5% (3/8) | 25.0% (2/8) | 25.0% (2/8) | 25.0% (2/8) | 25.0% (2/8) |
| plant_ce/cddm | 87.5% (7/8) | 87.5% (7/8) | 87.5% (7/8) | 87.5% (7/8) | 87.5% (7/8) |
| plant_ce/plantexpertvqa | 37.5% (3/8) | 25.0% (2/8) | 25.0% (2/8) | 25.0% (2/8) | 25.0% (2/8) |

最强对照是CDDM：同一8条图像，原库在缓存和decoder前缀都能读出7/8，但语言端8选1只对1/8。不能把这个结果概括成“Q-Former把信息全弄没了”。
PlantExpert上游3/8、下游2/8，提示该来源仍有域/表示局限；本轮不足以在编码器与Stage1投影之间作唯一归因。

## 3. 语言答案决策与图像依赖

每source8个候选都取原Train答案；每条probe都评估全8候选。物种词按原tokenizer字符offset提取，可多token；候选原大小写及长度影响概率。
物种词损失以候选前面的模板/冠词为条件，闭集排序不等于开放生成。

| 参数库/图像条件 | 整答案8选1 | 物种词8选1 | 自由生成EM | 自由生成F1 | 正确类物种词NLL |
|---|---:|---:|---:|---:|---:|
| parent/correct | 0.1250 | 0.1250 | 0.0625 | 0.412500 | 5.458222 |
| parent/zero_visual | 0.1250 | 0.1250 | 0.0625 | 0.412500 | 5.388453 |
| parent/wrong_visual | 0.1250 | 0.1250 | 0.0625 | 0.412500 | 5.446173 |
| plant_ce/correct | 0.2500 | 0.1875 | 0.1250 | 0.516667 | 1.831540 |
| plant_ce/zero_visual | 0.1875 | 0.1875 | 0.0625 | 0.495833 | 1.846037 |
| plant_ce/wrong_visual | 0.2500 | 0.1875 | 0.1250 | 0.516667 | 1.868132 |

均衡8选1机会水平为0.125；没有据16条结果声称显著性。parent正确/零/错图物种词排序都为0.125。CE物种词排序都为0.1875，正确图没有产生排序准确率优势；其完整答案排序和自由生成有个别变化，但正确图与错图主指标相同。
两个库正确图16probe生成都逐字复现上轮诊断，没有选一份更好结果。

### 对“只学模板”假设的修正

| 参数库/正确图 | 整答案NLL | 物种词NLL | 其余token NLL（含EOS） |
|---|---:|---:|---:|
| parent | 1.978797 | 5.458222 | 0.033247 |
| plant_ce | 0.587296 | 1.831540 | 0.001112 |

整答案下降不是只有模板改善：物种词NLL也从5.458222降至1.831540。但这没有变成可靠的图像条件物种选择，因此更符合“更新了答案分布/先验，未建立足够视觉—词汇对应”这一待进一步因果验证的解释。

## 4. MoE残差旁路：没有恢复识别

固定相同权重，使用现有router的`zero_specialist_routes(all)`，在capacity routing后把专家残差路由权重清零；保留shared dense FFN、LoRA与全部视觉前缀。不是另外训练的Dense对照。
完整残差参考复用刚完成并封存的同16probe结果；只新增旁路正确图与零视觉，不重跑参考。

| 库/正确图 | 完整残差物种词排序 | 旁路物种词排序 | 完整残差EM | 旁路EM |
|---|---:|---:|---:|---:|
| parent | 0.1250 | 0.1250 | 0.0625 | 0.0625 |
| plant_ce | 0.1875 | 0.1875 | 0.1250 | 0.0625 |

旁路没有恢复parent识别，也未提高CE物种词排序，CE自由生成反而下降。因此不支持“删掉MoE就是修法”；也不能据此证明MoE对所有任务/模型都无影响。

## 5. 语义注入的实际受检边界

当前调优恢复入口 `validate_agrimoe_task_isolation_shared_v1.build` 明确调用 `_replace_route_config(model, public=False)`。按冻结代码，该路径将显式task/concept/modality/visual语义路由scale设0并semantic_progress设0，保留token路由与视觉前缀。
这不是本轮新发现并复现的性能bug，而是必须如实说明的实验配置事实：**本轮不是完整语义条件注入分支的有效性检验**，不能把这些诊断直接推广为正式semantic-MoE设计的失败。
后续若检查知识注入，须另注册公开/预测语义条件的对照；禁止回填真实答案或reference-derived concept标签“恢复”效果。静态代码依据见`routing_contract_audit.json`。

## 6. 当前决策：先对齐，暂不风格SFT

1. 没有找到已证实的图像/问答错配或可直接改一行代码修好的生产缺陷。
2. 当前优先瓶颈范围为视觉前缀到语言物种决策的对齐；下一项修复实验应冻结语言端，单独检验连接器能否把可读出的视觉类别映射为正确物种词，避免语言端通过换主导答案降loss。
3. 对齐实验须在均衡Train上学会，再检查正确/零/错图的物种词选择和生成差距；还应分别监测PlantExpert的上游表示不足。此建议不是本轮已经完成的修复。
4. 视觉利用通过之前不追加回答风格SFT；通过后再覆盖识别、是非、病害描述等答案形式，并检查是否破坏视觉依赖。
5. 本轮不晋级、不替换权重、不宣称SOTA。正式Test与Native400预测保持原状，Native references未读取。

## 7. 预算、工程事件和审计

- 分层实验：224无答案LM sample-forwards、768候选teacher-forced sample-forwards、96自由生成、416 stage2 sample-forwards。
- 旁路实验：512候选teacher-forced sample-forwards、64自由生成、128 stage2 sample-forwards。
- 合计224无答案LM、1280候选teacher-forced、160自由生成、544 stage2 sample-forwards；0 optimizer updates、0 backward。不是新增这些数量的独立样本。
- 所有GPU任务使用用户授权GPU0，共享启动门槛24000MiB，allocator cap20GiB；未终止他人进程。
- 85项分层相关CPU回归、27项既有MoE/旁路CPU回归通过。两次GPU进程exit0，CPU完成审计均AUDIT_PASS；审计复算封存数据，不声称重放GPU过程。
- v1在任何GPU forward前因原答案大小写变体停止prepare；v2在新注册下按seed/sample_id SHA固定选择一条原Train代表写法，无标签修改、无得分选写法。v1源码、协议、注册与失败日志均保留。
- 初次config生成因误用默认Python导入路径失败，随后用指定GFM及静态budget读取完成；无GPU forward失败或自动重试。
- 原始特征、逐token候选损失、自由生成与state审计共同seal后才汇总；全部新forward仅使用80条Train-derived pack。
- CPU源追溯审计PASS不等于像素历史一致或Stage1数值迁移完全验证；CPU state检查也不冒充独立重载完整基座。

## 文件索引与本轮变更

- 新指标辅助：`scripts/agrimoe_crop_signal_metrics_v1.py`及对应测试。
- 新诊断入口：`scripts/diagnose_agrimoe_crop_signal_v1.py`、`v2.py`及对应测试。
- 新注册：`configs/development/agrimoe_crop_signal_20261016_v1.json`、`v2.json`、`agrimoe_crop_signal_moe_bypass_20261016_v1.json`。
- 新协议：`docs/AGRIMOE_CROP_SIGNAL_PROTOCOL_20261016.md`、`AGRIMOE_CROP_SIGNAL_PROTOCOL_20261016_V2_AMENDMENT.md`和本报告。
- 源追溯：`outputs/agrimoe_transfer_trace_20261016_v1/`。
- 分层诊断：`outputs/agrimoe_crop_signal_20261016_v2/`，含result、completion_audit、原始测量、seal与next_step_status。
- 旁路：`outputs/agrimoe_crop_signal_moe_bypass_20261016_v1/`，含单独注册的runner、原始测量、result与completion_audit。
- 未覆盖旧代码、模型权重、预测、冻结协议、cohort或references。

- 分层result SHA256：`3d741290de28701690a1002b2fe039b486334ecab15a70c0543f806693d970ac`。
- 旁路result SHA256：`644ff555bbbaa5476d4a6372305c2bf0f268faa36e82d07f26b8af0e3ffd5fa0`。

