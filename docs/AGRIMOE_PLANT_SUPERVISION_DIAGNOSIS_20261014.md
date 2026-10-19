# AgriMoE 植物识别监督与答案集中诊断

2026-10-14。只读Train/已消费Dev，CPU审计PASS，0模型forward/updates。不读取正式Test/Native答案，不修标签或scorer。

- 全Train23999 / Calibration缓存2283；固定Train512，已消费Dev256，其中植物识别43(CDDM22/Plant21)。
- PlantExpert task1 Dev全部21条标准化答案均在全部Train出现，固定512仅14条seen。Seen=同dataset/task1完整标准化答案精确匹配，不是物种别名，也不证明图像覆盖。
- PlantExpert固定Train task1共43，Grape严格答案5/43(11.63%)；joint Dev输出Grape16/21(76.19%)。parent Dev输出Tomato17/21(80.95%)，说明答案集中并非新训练独有。
- 原流末64曝光Plant task1共8，Grape1；末128曝光Plant task1共14，Grape2。无连续Grape完整曝光，Plant task1子流最大连续Grape长度1；不能据此证明末段Grape过量导致集中。
- joint Plant task1 F1 .143235，taskweight2 .132653，parent .296825；全体植物类别小涨不能掩盖此source退化。
- raw answer/完整normalized/prefix-stripped描述统计分别记录，prefix stripping不用于评分或模型选择。碰撞定义相同dataset/task/question/mode/options但different normalized answers，不能直接当错误标签（同问题不同图像答案可以不同）。
- 未发现足以自动改标签的确定工程缺陷；不声称类别数或视觉路径根因已经定位。

## 下一项可检验方案

- 显式视觉对比辅助语言损失：仅Train task1短entity答案eligible，正确视觉应比分配错图更支持同正确答案；候选加入.1×mean(mask×relu(.1+correctLM−wrongLM))，control不加入。
- Train错图同dataset/task、不同pair/视觉SHA且启发式entity token签名不交。短回答过滤模板词、pureYes/No排除，donor可复用；不修改监督答案/评估scorer。
- 签名不交只是假负例风险控制，不保证物种语义真正不同；对比项可有噪声，必须两臂固定预算实证，不预先宣称有效。
- 两臂均做正确/错视觉forward，candidate额外反传成本不等价control；报告预算而不宣称FLOPs匹配。
- 首次forward前另注册唯一固定margin/coefficient方案，失败不扫参/不扩大。

## 产物与测试

- configs/development/agrimoe_plant_supervision_20261014_v1.json。
- scripts/audit_agrimoe_plant_supervision_v1.py及tests/test_audit_agrimoe_plant_supervision_v1.py：14 CPU单测通过，含mock实际合同/bytesseal/单cache读/seen/冲突解释测试。
- outputs/agrimoe_plant_supervision_20261014_v1/{report.json,rows.json,train_summary.json,run.log}。
- tokenizer/截断验证未执行；此最小诊断不能判断answer truncation。
