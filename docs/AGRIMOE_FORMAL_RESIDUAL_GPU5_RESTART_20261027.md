# seed20261052：用户授权 GPU5 从头重跑

- 原 GPU4 trial 在 control 完成91次更新后、下一次更新的 backward 中 OOM。
  没有 `control.pt`、`candidate.pt` 或完整 measurement seal；不能声称从第91步恢复。
- 原始失败文件只读保留；经审查的元数据摘要位于
  `experiment_results/agrimoe_formal_residual_seed20261052_gpu4_failure_20261027.json`。
- 用户在获知无中间checkpoint后改选 GPU5，授权一次完整重跑。
- 新注册：`configs/formal_comparisons/stage3/agrimoe_direct_residual_gpu5_restart_20261027_v1.json`。
- 新 trial：`agrimoe_direct_residual_formal_full_20261027_seed20261052_gpu5_v1`。
- GPU5 UUID：`GPU-6277c062-34f6-99c8-c94b-728ea2a63b82`。
- 固定 parent、seed、Train/Development、优化器、损失、每臂4epoch/752更新、生成设置全部不变。
  两臂合计1504更新/191992曝光；parent+两臂七组共15981生成请求。
- 共享GPU5，上限20GiB，启动空闲至少24000MiB；无墙钟超时，零自动重试。
- 不改 Python 源码、原注册或旧控制计划，避免使仍运行的 GPU6/7 的源码哈希校验失败。
- 新配置保留三个seed槽位以兼容已有合同，**只授权启动新GPU5 trial**。
  GPU6/7槽位引用原ID、原输出目录，已有目录也使launcher拒绝再次启动；不重跑这两个seed。
- 新trial输出写入既有cohort根目录下的全新子目录，不覆盖原失败目录。
- 后续汇总需要逐seed绑定各自的原始registration审计。原finalizer不会自动替换失败slot；
  不能修改旧registration或伪造receipt使其通过。替换aware的离线汇总在live worker结束后另行处理。
- 保留所有失败开销；不把这次重跑当作第四个独立seed，不据此挑选最好结果。
- 本次不自动合并PR、不访问Test/Native、不宣称独立确认或SOTA。

CPU检查：

```bash
CUDA_VISIBLE_DEVICES='' PYTHONPATH=. /home/remote/anaconda3/envs/GFM/bin/python \
  -m pytest -q tests/test_formal_direct_residual_v1.py
CUDA_VISIBLE_DEVICES='' PYTHONPATH=. /home/remote/anaconda3/envs/GFM/bin/python \
  -m scripts.train_agrimoe_direct_residual_formal_v1 --mode validate \
  --config configs/formal_comparisons/stage3/agrimoe_direct_residual_gpu5_restart_20261027_v1.json
```

本轮验证：16项相关CPU测试通过（14条既有依赖warning，90.61秒）；
新旧配方/数据/parent/评估/资源合同一致性检查通过；源码树SHA保持
`8d7a541a3b806e021c0aed7d386b4638661fa39572062d8d0119a74f51e9b6f1`。
