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
