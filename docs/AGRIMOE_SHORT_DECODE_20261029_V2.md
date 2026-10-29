# 短答案解码 v1 初始化失败与 v2 执行

2026-10-29 14:04（Asia/Shanghai），PR #26 的 v1 launcher 和 GPU6 worker 已启动。
worker 在加载历史父模型时遇到 `FileNotFoundError`，83.089 秒后 exit1；
没有进入 generation，没有 min2/min1 结果、measurement seal 或有效评分。
原始失败 receipt、日志和注册留在 v1 工作区，聚合失败证据及哈希见
`experiment_results/agrimoe_short_decode_20261028_v1_failure.json`。
更早的显存预检阻断发生在进程创建前，与本次实际运行失败分别记录。

## 原因与最小修复

`original_asset_paths` 原来只适配 formal 和 update-stability 两处 ROOT，
深层 `visual.checked -> contracts.checked -> regularizer._path` 仍从隔离源码目录
寻找相对路径 checkpoint；基础参数库的 `audit.checked` 也有独立 ROOT。
修复在同一受限 context 中适配这两处解析器，并在正常、嵌套、异常退出时恢复。
解码输出 ROOT、真实资产的哈希校验、prompt、scorer 和历史模型实现保持原合同。

CPU preflight 现在额外检查父模型绑定、source 配置的四项模型输入、Qwen 文件与基础参数库，
使用模型加载的实际解析链。预检不构造模型、不反序列化权重、不执行 GPU forward。
回归测试先在旧实现复现路径错误，再验证修复、SHA 拒绝和异常恢复。

## v2 获批运行

- 新 ID：`agrimoe_short_decode_20261029_v2`；新输出：`outputs/agrimoe_short_decode_20261029_v2`。
- 注册：`configs/development/agrimoe_short_decode_20261029_v2.json`；仍用同一 runner。
- 控制计划：`../autoresearch/plans/agrimoe_short_decode_20261029_v2.json`。
- 两个固定 candidate seed、完整2283条已消费 Development、min2精确重放门槛、
  min1干预、9132请求、零更新/反向、seal/receipt/CPU audit 合同全部沿用。
- 2026-10-29用户明确批准 GPU7 UUID `GPU-1de8deba-8f38-86a3-1300-f9fbf0d5527b`，
  shared20GiB 上限，启动空闲至少24000MiB，单worker，最多86400秒，零自动重试。
- **execution_enabled=true / approved_by_user=true**。这是用户单独批准的新运行；
  v1失败保留，v2仍禁止自动重试。
- v1 失败工作区与 GPU5 正式训练工作区不修改；不自动进行 SFT/DPO/GRPO 或合并。

在 v2 工作区执行 CPU 预检：

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /home/remote/anaconda3/envs/GFM/bin/python -m scripts.compare_agrimoe_short_decode_v1 \
  --mode preflight --config configs/development/agrimoe_short_decode_20261029_v2.json \
  --config-sha256 1c8834195ccef92d59aa7c8651ba6026248ce20e3fe7fb076df4ad18c3e24d65 \
  --asset-root /home/remote/lichen/code/AgriMoE/AgriMoE
```

CPU 预检通过不能证明 GPU 初始化指纹或 min2 重放通过；真实效果需另行完成运行和审计。

## 本次验证

- 解码与正式 residual 相关 CPU 测试：67通过（其中解码51项），14条既有依赖warning。
- 真实资产 CPU preflight：PASS，2283条，未加载模型。
- 新增回归用例在旧实现失败、修复后通过；缺文件与SHA漂移被拒绝。
- Ruff、py_compile、git diff --check通过；完整CI和独立GPU重放尚未完成。
- v2 source tree SHA：`f81e9779d8dcb835239d871886f6f589b9a774ca5b0dc2cd250fe2448c52e2ec`。
- v2在本轮获批，启动前重新验证并提交；真实结果须运行及CPU审计后报告。
