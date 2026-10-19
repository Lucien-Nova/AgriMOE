# 冻结Train-only契约诊断审计

18条件已完成、退出0，只有固定96条Train，没有optimizer/calibration/Test forward。
每模型所有条件权重指纹一致；无原始reference或prediction文本落盘。
首次多模型进程残留引用导致self-cap OOM，旧日志保留；v2按模型隔离、
Dense6条件SHA验证复用，无重复Dense推理。

报告：outputs/agrimoe_train_contract_probe_20261010_v2/report.json
证据快照：outputs/agrimoe_paper_evidence_20261010_v4/RESULTS.md

结论：padding与格式有显著量级的Train点估计变化，但非独立验证；
oracle加入后当前public-trained权重反而下降，存在概念query契约敏感性，
不是Test标签泄漏的直接证明。它同时改变有效query预算，不作纯标签因果解释。

下一固定方案为public semantics + canonical format + left padding，
仅在新注册Development一次性验证，不扫描旧400确认，不重新计算旧正式Test。
当前没有新可替换的正式模型，Goal未完成。
