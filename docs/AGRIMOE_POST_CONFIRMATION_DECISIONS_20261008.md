# 独立确认后的自主决策规则（尚未执行门槛判定）

本记录在当前四臂未seal、references未读取时创建，不是新模型或结果声明。

## 若所有预注册gates通过

- 候选仍不是最终AgriMoE；下一步是独立重复验证，不立即promote。
- 训练重复采用相同4096 fit cohort、相同LoRA16/alpha32/dropout0、LR1e-5、
  grad accumulation8、固定最后512 updates；不得使用验证或已曝光确认集挑checkpoint。
- 预先建议重复种子20261005、20261006；实际训练前必须独立注册并校验模型/数据身份。
- 新的独立确认必须使用未触碰的cohort，不把当前400样本再次评分冒充新holdout。
- Dense重复验证不能证明MoE贡献；MoE机制结论仍需要同backbone/预算的独立对照。

## 若任一gate失败

- 保留负结果、停止promote，不对当前400 cohort扫描新prompt、parser或超参数。
- 返回Train/开发集契约与覆盖审计。
- 既有Train-only标签审计可作为检查线索：health499 consistent、2 explicit conflict、
  10 metadata unresolved、1 answer unresolved；crop1536 consistent；其它2048不在结构化范围。
- 未解析项不当作错标签；QA文本与元数据冲突不证明图像真值，需核实源注释/图像后
  才能在新候选注册中决定排除或修复。不能自动重写当前冻结答案。
- 新候选只在Train/开发集选择，之后另注册未触碰的独立确认数据。

## 已核验的Train-only证据

- 注册：`configs/formal_comparisons/stage3/native_fit_label_consistency_20261004_v2.json`，SHA256 `9e54f2d232ec7394779fc108cc62d7a9bf35da99999f6d1aa58ed9855fe5c30a`。
- 报告：`outputs/native_fit_label_consistency_20261004_v2/audit_report.json`，SHA256 `19d772949ed52b33e1b9ee729ab846cafa2b2abae364a72a68bc6792feddd1cf`。
- fit public与当前候选4096 fit一致，SHA256 `7c0048898420a4ddd38f4948fad059dae9da4768b9672b3af03d267513f9325a`。
- 审计不修改源标签、不读取confirmation/Test标签、不进行model forwards。
- 本轮未启动重复训练或候选修复，必须等待当前预注册确认判定。
