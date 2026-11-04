# 修复后的v2：用户授权GPU0新运行

2026-11-04用户明确要求启动训练。本次使用PR #35已提交的v2源码，
以新手动运行检查重放并按门槛执行Plant采样对照，不自动重试PR #34的失败v1。
v1全部失败证据、默认关闭v2修复配置和既有CPU工程报告保持原样。

运行注册：`configs/development/agrimoe_content_replay_sft_20261104_v2_gpu0.json`。
默认关闭配置`agrimoe_content_replay_sft_20261104_v2.json`继续关闭，原hash不变。
唯一新输出：`outputs/agrimoe_content_replay_sft_20261104_v2`（位于本次独立worktree）。
控制计划：`../autoresearch/plans/agrimoe_content_replay_sft_20261104_v2.json`。
独立stacked Draft实验PR依赖工程修复PR #35，不将工程验证冒充训练结果。

## 固定科学与资源合同

使用seed20261052原正式candidate作为起点，两臂都只更新3686400个LoRA参数，
bridge/residual冻结，fresh AdamW LR1e-5、WD.01、betas(.9,.999)、eps1e-8、clip1，
micro1×accum32、eval-with-grad/BF16、原答案packing256+EOS及CE+.1原视觉语义项。
标签、prompt、scorer、greedy/min1/max96/batch1和固定最终checkpoint保持不变。

每臂128更新/4096唯一Train曝光：CDDM均2048条且逐更新样本集合相同。
control的Plant生成/short各1024条（六task每批2/4/4/2/2/2），
candidate生成1536/short512条（3/2/2/3/3/3），来源总比例不变。
只根据Train来源/task与seed选样，不根据答案或Dev错题挑选。
原23999 Train/2283已消费Development，不读Test/Native，不宣称FLOPs匹配或独立确认。

选择空闲GPU0 UUID `GPU-cda6fe81-63da-c256-362d-226bd355b6e1`，
启动前要求无计算进程、空闲至少24000MiB，allocator cap20GiB。
单worker串行两臂，加载/生成/训练/封存总计最多43200秒，零自动重试，不干预其他进程。
预算仍为256 optimizer updates、8192曝光/backwards/training LM forwards、
6849 generation requests、15041 Stage2 forwards、最多657504 generation LM forwards。

## 检查顺序与v2阶段证据

先重放原baseline的完整初始化指纹和2283条min1输出，再训练control。
control最终bank和2283条输出必须逐项精确重放PR #32 LoRA候选，才开始新配比candidate。
失败即停止，不放宽门槛；候选是否执行以实际阶段记录为准，不预填运行成功。

v2会在setup及各个完成的训练/生成阶段先保存predictions、plans、reports/receipts、
bank/optimizer、request trace和执行环境/RNG摘要，fsync并stage seal后再进行断言。
control失败时先保存输出差异条数和权重差异，不再丢失刚完成阶段的证据。
未返回训练函数的中途状态不保证保存，不冒充per-step resume。
成功时16项联合seal绑定全部阶段manifest和重放诊断，launcher记录真实退出/耗时，
自动由CPU auditor校验阶段/最终证据一致性后评分；失败不评分。

原candidate相对baseline/control的五项门槛均保持：overall macro/micro不降、
Plant gain≥.02、short不降、CDDM单任务退化≤.02。
不自动扩seed、转下一阶段、Test、晋级或合并。

## 验证与限制

v2源码保持PR #35 commit4859441及source tree SHA256
`800cc11688be4edd17d57697efe40026baba56e70b390d9a7fc9aa898eff5c22`。
已有108项相关CPU回归通过，其中新增24项；本次在新worktree重跑24项并进行真实资产CPU预检。
本次仅新增授权运行配置/文档/启动摘要，没有修改scripts/agrimoe/tests。
完整CI尚未核验，GPU数值重放差异的原因仍待验证，不因已修复证据保存就宣称解决。

授权运行注册SHA256：`67b24a3d9d587662bb0b5c4242aec8b2d6998d65d99d04e97d8738b3565be6ac`。

```bash
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /home/remote/anaconda3/envs/GFM/bin/python -u -m scripts.train_agrimoe_content_replay_sft_v2 --mode run --config configs/development/agrimoe_content_replay_sft_20261104_v2_gpu0.json --config-sha256 67b24a3d9d587662bb0b5c4242aec8b2d6998d65d99d04e97d8738b3565be6ac --asset-root /home/remote/lichen/code/AgriMoE/AgriMoE
```

运行目录：`/home/remote/lichen/code/AgriMoE/.worktrees/content-replay-sft-v2-gpu0-20261104`。

本次24项v2 CPU测试通过，真实资产预检通过：23999 Train/2283 Development/两臂128批。
控制计划SHA256：`22e39b1ec7e9363ca3766cb4721dd7f98a92d09f0bf8b4e0386a702b9e6b6b62`。
