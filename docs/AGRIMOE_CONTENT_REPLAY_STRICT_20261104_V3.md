# 确定性Plant采样对照v3

用户于2026-11-04要求直接启动完整训练。PR #37在实际GPU验证默认后端的两次更新不一致，
严格确定性策略则逐micro梯度、clip、更新后bank/optimizer全部精确一致。
本轮以全新注册在baseline、control、candidate所有模型执行中统一使用严格策略。
这改变数值执行策略，因此建立新的同策略baseline/control，不要求复现历史非确定性输出，
不是回改或放宽v1/v2原门槛，所有历史失败保持不变。

固定seed20261052原正式checkpoint；两臂LoRA-only，bridge/residual冻结。
control为Plant配额2/4/4/2/2/2，candidate为3/2/2/3/3/3；CDDM每批16且逐步样本集合相同。
每臂128updates、4096唯一曝光，micro1×accum32，fresh AdamW LR1e-5、WD.01、
betas(.9,.999)、eps1e-8、clip1，原答案/EOS、CE+.1语义项、BF16、固定final不变。
同23999Train/2283已消费Development，greedy/min1/max96，prompt/scorer保持原样。

启动前设置CUBLAS_WORKSPACE_CONFIG=:4096:8；worker整个模型执行进入strict_determinism：
deterministic algorithms=True且warn_only=False，cuDNN deterministic=True/benchmark=False，
TF32=False，关闭flash及memory-efficient SDPA，开启math SDPA。
每个阶段记录实际backend快照，审计要求与策略完全相符。

control前两次更新使用原训练stepper的无额外forward观察器，逐项匹配PR #37
`strict_0`封存的68个事件（64个micro梯度、2个clip后梯度、2个更新后bank/optimizer）。
匹配后继续剩余126updates；失败保存诊断并停止，不进入candidate。无额外更新预算。
这只验证两步重放，完整128步结果不是预填通过，也不声称跨设备/进程可重复性。

v2的阶段先保存后检查逻辑完整保留：setup、baseline_generation、control_training、
control_generation、candidate_training、candidate_generation，最后joint seal与真实退出receipt。
成功后CPU审计验证每臂目标、optimizer、冻结bank、实际strict快照、第一两步诊断和全部预算后评分。
原candidate相对新baseline/control的效果门槛均保持：overall macro/micro不降、
Plant增益≥.02、short不降、任意CDDM任务退化≤.02。通过也不自动晋级/合并/扩seed。

GPU0 UUID GPU-cda6fe81-63da-c256-362d-226bd355b6e1，启动前无compute apps且空闲≥24000MiB，
allocator cap20GiB，单worker串行两臂，加载/生成/训练/封存最多43200秒，零自动重试。
总预算256updates/8192曝光与反传/6849generation requests/15041Stage2 forwards，
generation LM forwards最多657504。数学SDPA可能更慢，不能沿用原后端速度保证。

94项相关CPU回归通过，其中v3新增13项；包括位级两步探针门、策略漂移拒绝、
新baseline封存、实际worker失败路径、原目标/采样/阶段证据回归。
真实资产CPU预检通过：23999Train/2283Development，两臂128批。
Ruff/py_compile/diff通过；完整CI未核验，真实完整训练与效果结果待运行。
