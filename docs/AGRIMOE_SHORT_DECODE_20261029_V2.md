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


## 2026-10-30 完成结果

GPU7 worker 成功完成全部9132次生成，实际耗时24634.13秒（6小时50分34秒），
约于2026-10-29 21:09:53（Asia/Shanghai）结束。两个seed的min2均与对应历史输出
逐行精确一致，随后完成min1；联合seal、真实exit0 receipt及CPU audit均通过。
实际Stage2 forwards9132、generation LM forwards226823、optimizer updates/backwards均为0。
本次复核当前seal/receipt及聚合报告hash一致。

| 指标 | seed | min2 | min1 | 变化（百分点） |
|---|---|---:|---:|---:|
| Plant short task-correct（382条/seed） | 20261053 | 29.32% | 55.50% | +26.18 |
| Plant short task-correct（382条/seed） | 20261054 | 35.08% | 62.30% | +27.23 |
| Plant short task-correct，两个seed均值 | 两者 | 32.20% | 58.90% | +26.70 |
| 全cohort primary macro dataset-task | 两者 | 51.17% | 56.85% | +5.69 |
| Plant来源 primary | 两者 | 31.67% | 42.94% | +11.28 |
| CDDM来源 token F1 | 两者 | 70.43% | 70.43% | 0.00 |

两个seed的CDDM六项任务指标全部不变；空输出四组均为0，三个预注册描述性检查均通过。
Plant仍有小幅退化：task3的F1下降0.064/0.193个百分点，task5下降0.482/0.335个百分点
（seed53/54）；task0不变。short两任务明显改善，generation task4也改善。
不能把整体改善描述为每个Plant任务都改善。

109条Plant short二元参考子集：seed53的精确正确数21→92，seed54为12→92；
首词正确但继续多答的数量70/80→0。这些是固定原scorer之后的辅助诊断，未放宽正确性标准。

结论：单token后EOS被min2阻断，确实造成了较大的输出合同损失；
固定checkpoint无需训练就能恢复相当部分短答案表现。min1后平均正确率仍为58.90%，
不能推断全部剩余错误都是格式问题。该结论仅适用于已消费Development上的两个candidate，
没有覆盖control/parent的min1公平比较、第三seed的min1或独立确认，不宣称SOTA。
保留原正式min2分数与v1失败，未自动替换模型或启动SFT/DPO/GRPO。

可提交聚合结果及证据hash：`experiment_results/agrimoe_short_decode_20261029_v2_result.json`。
完整逐样本证据继续只保存在本地ignored outputs。
