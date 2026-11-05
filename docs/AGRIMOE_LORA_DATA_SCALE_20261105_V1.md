# LoRA-only 扩大训练数据覆盖：CPU 准备草案

用户于 2026-11-05 提议在更大数据量上直接做 LoRA 微调。本轮准备独立的数据覆盖实验，
继承 PR #38 的严格数值策略；用户随后提出多卡，本草案改为双卡分别跑两臂。
不自动启动新训练。注册为 proposal，execution 关闭、runner 为 null；
设备和运行预算尚未冻结。这不是已有 128 步 runner 可直接执行的配置。

## 依据与问题

PR #32 的同流对照中，LoRA-only 将总体主指标从 57.28% 提升到 57.91%、Plant 主指标从
44.07% 提升到 45.01%，而 bridge/LoRA/residual 完整更新退化。支持研究缩小更新范围，
但只验证一个 seed、4096 条曝光，未通过 Plant 相对原起点至少 2 个百分点的门槛。

PR #38 严格策略 v3 已退出 0、CPU_AUDIT_PASS、前两步 68 个回放事件通过。
baseline/control/candidate 的总体主指标分别为 57.06%/57.54%/57.69%，Plant 为
43.88%/44.26%/44.59%；两臂各 128 更新、4096 唯一曝光。效果门槛失败、不晋级。
这些分数不能与不同数值策略的历史运行作逐位或直接因果比较，也不能据此断言模型欠拟合。

当前正式缓存为 11999 CDDM +12000 Plant Train，2283 条已消费 Development。
增加同一批数据的 epoch 与增加不同训练图像是不同干预。本草案检验后者，
同时保留一个更新预算相同的重复采样对照，避免把更多更新的效果全部归给更多数据。

## 数据与匹配对照

本地已有完整五源 95996 行 Train 清单和 752 个缓存 chunk。
仅提取其 PlantExpertVQA 80000 行，不混入其他四源，不改变现有双源模型的模态任务范围。
这些 Plant 行为 80000 个不同图像内容哈希、一图一问，short 19000 / generation 61000。
六个现有 task 的配额为 10000/9220/9780/12000/17000/22000。

| 项目 | control | candidate |
|---|---|---|
| 初始化 | 原正式 seed20261052 candidate | 相同；不用未晋级 SFT 权重 |
| 可训练参数 | 仅原 LoRA，3686400 个 | 相同 |
| Plant 数据池 | 原 12000 行，按 task 确定性循环 | 扩充 80000 图像，每行一次 |
| Plant 曝光 | 80000 | 80000 |
| CDDM | 原 11999 行一次 | 相同样本、相同 update/position |
| 总曝光 | 91999 | 91999 |
| 更新 | 2875，micro1×accum32，最后31条 | 相同 |

候选按预先固定的 source/task 顺序产生位置；对照从对应 task 的旧池填入相同位置。
不依据答案长度、loss、Dev 错题或分数选样。实际 token 数及 FLOPs 可能不同，不能称算力匹配。
这次 CDDM 约占曝光 13.04%，与最近 50% 的小实验不同；两新臂保持此比例完全相同。
新候选不能仅与旧 128 步成绩比较来证明数据覆盖效果。

## 训练与评估草案

每臂 fresh AdamW，LoRA LR1e-5、WD.01、betas(.9,.999)、eps1e-8、clip1，
原完整答案 max256+EOS，CE+.1 原语义项；冻结所有非 LoRA 参数。
沿用 eval-with-grad BF16 和 strict-v1，固定最终 checkpoint，不按 Dev 挑 epoch。
LoRA-only 时视觉语义辅助项没有可训练视觉路径，保留它用于保持损失/证据合同。

每张卡各生成一个同策略 baseline 和一个 final，合计 4×2283=9132 条，
greedy/min1/max96/batch1，prompt/scorer 不变。两臂各自初始化同一 parent，
在任一臂训练前封存两个 baseline；控制器检查完整初始模型指纹、Development 顺序、
prompt/视觉输入证据和 baseline 输出完全一致后才释放训练屏障。
严格策略并不保证跨 GPU 一定逐位相同；不一致就停止两臂并保留证据，不放宽检查或自动重试。
两臂 final 联合 seal 和各自真实成功退出后 CPU 审计；候选相对共同 baseline 及 control 均需 overall macro/micro
不降、Plant 主指标至少 +.02、short 不降、任一 CDDM task 下降不超过 .02。
单 seed 仅探索，不替换正式模型，不宣称稳定收益或 SOTA；多 seed 需另行注册。
Test/Native、独立确认和后续自动训练均不在本轮范围内。

拟定整轮上限：5750 updates、183998 Train 曝光/反传/teacher LM forwards、9132 generation
requests、193130 Stage2 forwards、generation LM forwards ≤876672，两个独立单卡 worker
并行两臂，不使用 DDP，不增加全局 batch/更新次数。额外 2283 次基线生成计入本轮预算。
一臂失败时控制器停止自己的另一 worker 进程组，保留两臂产物，不对未完成配对评分。
每 worker 最多36小时（含基线屏障等待、加载、训练、生成、封存），控制器整轮最多36小时，
总 GPU 预约不超过72小时；每卡 allocator20GiB、启动前无 compute apps 且空闲≥24000MiB。
零自动重试。这是预算提案，不是已获资源授权。两个不同 GPU UUID 均留空。

PR #38 的阶段时间为 control 4096 条训练约1905秒、candidate约2098秒；每次开发生成约
2.6–3.0小时。线性估算新单臂训练约12–15小时；两卡并行后每卡各做一次基线和最终评估，
整轮约20–30小时。相较串行预估36–48小时可缩短等待，总计算量不会减半，
并且增加了一次独立基线生成。样本长度、共享 I/O、GPU 竞争和输入适配可能改变速度。

## 已完成 CPU 检查及其边界

`scripts/prepare_agrimoe_lora_data_scale_v1.py` 在关闭 CUDA 的进程中检查：

- 绑定清单、旧缓存审计、缓存状态/完成标志、registry 的 SHA256；重新核验全部四个清单 shard。
- 遍历 Train 清单重算 Plant 数量、唯一 sample/image/group、task/mode 配额。
- registry 只投影 role/image_sha256，排除所有非 training 角色的内容哈希；交叠为0。
- 缓存 chunk-set 元数据与数量一致；记录的 Stage-1/DOFA checkpoint 哈希与旧缓存审计一致。

结果为 `CPU_ASSET_METADATA_PASS_NOT_TRAINING_PREFLIGHT`。
没有打开 Test 问答或预测，没有模型加载/forward、训练、评分或 CUDA 初始化。
检查不重新哈希视觉 chunk 文件、不加载实际 tensor，不代表训练入口或数值输入已验证。
继承的历史去重审计也不能冒充新近重复审计；这些是 Train 覆盖，不是新 holdout。

14 项 CPU 测试覆盖重复 sample/image/group、非 Train 行和内容冲突、task/mode 错配、
registry 列投影、encoder/chunk/count/完成状态漂移、禁止把准备配置直接启用。
只声明相关检查，完整 CI 和真实 GPU 路径未验证。

## 启动前仍需完成

旧 fullscale 缓存使用原 question ID，当前双源缓存使用带来源的 sample ID，必须显式映射。
需验证每个选中 chunk 的实际哈希、tensor shape/dtype/有限性、视觉预处理、文本 embedding 来源、
prompt、label-blind 输入和原答案/EOS packing，而非只凭 encoder checkpoint 哈希相同。
再冻结双臂匹配流并开发 worker/controller、周期性 checkpoint（含 optimizer/RNG/数据位置）、
receipt/seal 和独立 CPU 审计；控制器须实现双基线屏障、另一臂失败时的终止，以及双 receipt
与联合 seal 的拒绝路径。恢复必须另经人工注册，不设置自动重试。
源码和运行注册提交后，才能冻结两张实际空闲 GPU、预算和启动命令。

重跑 CPU 资产检查（output 必须为新文件）：

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /home/remote/anaconda3/envs/GFM/bin/python -m scripts.prepare_agrimoe_lora_data_scale_v1 \
  --config configs/development/agrimoe_lora_data_scale_20261105_v1.json \
  --output /tmp/agrimoe_lora_data_scale_new_asset_check.json
```

Git 中仅保存代码、草案及经审查聚合摘要/哈希，不包含原始问题、答案、预测或权重。
