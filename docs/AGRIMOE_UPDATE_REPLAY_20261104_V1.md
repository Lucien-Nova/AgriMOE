# 首次更新数值复现诊断

用户要求解决重复控制线重放失败。历史证据显示前32条loss相同、第一次梯度范数不同。
本轮仅执行原Train流前两批：原后端设置两次、严格确定性设置两次，独立恢复相同初始bank，
每次2次更新/64曝光，共8 updates/256曝光，无生成、无Development评分或Test/Native访问。
GPU0无其他计算任务、20GiB cap、启动空闲24000MiB、单worker最多3600秒、零自动重试。

复用原训练loss、目标、累积、裁剪与AdamW；观察包装器在每次backward完成、clip后及step后
记录梯度/参数/optimizer指纹，保存原目标receipts/step reports，阶段完成即封存。
没有修改历史runner、失败产物或原位级门槛。不能把新确定性结果要求等于历史非确定性结果。

严格策略：启动前CUBLAS_WORKSPACE_CONFIG=:4096:8、deterministic algorithms开启且不允许
warn-only、cuDNN deterministic开启/benchmark关闭、TF32关闭、SDPA flash/memory-efficient关闭，
math开启。配置以context manager隔离并恢复；未支持的确定性算子直接失败，保留已产生证据。
“原设置”也继承进程的CUBLAS workspace，但算法标志与SDPA保持原默认；不是严格复现旧环境。
若严格策略连续两次的逐micro梯度、clip、bank和optimizer均相等，才认为在此固定两步诊断上
恢复数值可重复性，不宣称跨硬件、全训练、生成或SOTA已验证。

44项相关CPU检查通过：设置恢复、必须预设CUBLAS、生产stepper观察位置、hook清理、
固定预算/范围拒绝及原目标/阶段证据回归。完整CI未核验。新GPU证据必须等待实际运行。

## 真实GPU验证结果

2026-11-04 18:02完成，worker exit0，实际耗时417.56秒（约6分58秒），
完成全部8次更新/256曝光/反传，零生成，CPU审计通过。

|后端策略|重复两步梯度/clip/更新trace|最终参数+optimizer|第1步clip前norm（两次）|
|---|---|---|---|
|原默认算法/SDPA|不一致|不一致|4.2970967293 /4.2970046997|
|严格确定性|逐项完全一致|完全一致|4.3205423355 /4.3205423355|

原设置第一次差异在第1步的第6个microbatch反向传播后；严格设置两次68个事件全部相同，
包括64个累计梯度指纹、2个clip后指纹、2个参数与optimizer状态指纹。
该实验证明在固定GPU/模型/输入的两步范围内，严格策略修复了数值可重复性。
未单独隔离具体非确定性算子，不把源代码中index_add/scatter的存在当作唯一因果证明。

后续完整训练必须显式启用严格策略，并以相同策略建立新对照；
不能要求新的确定性训练结果逐位等于历史非确定性结果，也不能回改旧实验门槛。
本轮未追加128步训练、其它种子或Test评估，不宣称这些范围已验证。
科学配方和对照资格须在新的注册中统一，不能静默放宽原重放门槛。

工程结果与hash：`experiment_results/agrimoe_update_replay_20261104_v1_result.json`。
实际阶段bank/optimizer/receipts和逐micro梯度指纹保存在本地outputs，不上传权重或样本文本。
