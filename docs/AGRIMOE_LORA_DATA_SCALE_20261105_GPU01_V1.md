# GPU0/1 大数据 LoRA-only：已授权运行注册

用户于2026-11-05明确选择GPU0和GPU1，批准此前提出的双臂并行大数据LoRA实验。
独立Draft PR #39（依赖PR #38）；不合并、不覆盖历史注册或旧失败。
之前proposal继续关闭；新runtime为`agrimoe_lora_data_scale_20261105_gpu01_v1`。

## 固定训练合同

|项目|control（GPU0）|candidate（GPU1）|
|---|---|---|
|parent|原正式seed20261052 candidate|相同，不接未晋级SFT|
|可训练范围|仅原3686400个LoRA参数|相同|
|Plant曝光|旧12000行按task循环至80000|80000不同图像、一图一问、一次|
|CDDM|原11999行一次|相同样本、相同batch/position|
|总曝光/更新|91999 /2875|相同|
|micro/accumulation|1/32，最后31条|相同|

source/task位置严格匹配，新增Plant按缓存块保持读取局部性。
两臂fresh AdamW、LR1e-5、WD.01、betas(.9,.999)、eps1e-8、clip1。
原完整答案max256+EOS、CE+.1原语义项、eval-with-grad BF16、strict-v1、fixed final。
不改prompt/scorer/greedy/min1/max96/batch1；实际token/FLOPs可能不同。

## 真实CPU数据检查

完整遍历四个Train清单及752个visual chunks，实际哈希全部匹配。
准备了原23999+扩充80000共103999个可索引样本，两臂分别引用自己的91999条流。
扩充缓存问题已经带formal prompt；适配器验证该prompt与原清单一致，再恢复原始问题，
交给既有training_batch只格式化一次，原答案不改。
ID显式改为`plantexpertvqa::<question_id>`，task description与旧池统一。
所有选中视觉tensor shape/dtype/有限性、modality、文本embedding形状/有限性通过；
Stage1/DOFA来源哈希一致。当前use_text/use_task均false，缓存文本embedding不参与推理条件。
训练仍经原sanitize清除概念真值输入，实际因果token/EOS由原loss helper逐样本验证。

80000个不同图像哈希与registry非training身份交叠为0；缓存视觉token与当前2283 Dev精确交叠为0。
没有新做感知近重复审计，不能把exact checks说成新近重复审计或独立确认。
`ready_scope_v2.json`追加澄清此范围，保留初始ready不覆盖。
未读取Test问答/预测、Native，不加载GPU模型或正式评分。

## 双worker、停止与恢复证据

GPU0 UUID `GPU-cda6fe81-63da-c256-362d-226bd355b6e1`；
GPU1 UUID `GPU-abd59f3c-32e3-aeca-8b87-94720edc5d25`。
用户选择时有其他进程，随后它们自然退出；启动前重新要求无compute apps和空闲≥24000MiB。
每卡allocator上限20GiB，不干预其他进程。
每worker/controller最多129600秒（36小时），包括加载、基线、屏障等待、训练、生成与封存；
双卡预约上限259200 GPU秒（72 GPU小时），零自动重试，不追加seed/epoch/其他卡或阶段。

每张卡先生成2283条baseline并独立seal；两卡完整初始化指纹、Dev顺序、原prompt/视觉证据和
baseline预测必须完全一致，控制器才写屏障释放训练。一致性失败立即停两组，不放宽门槛。
其中一组失败、超时或控制器中断，只终止控制器自己启动的worker进程组。

每步append-only写入loss/token/visual/semantic receipts和实际optimizer报告并fsync。
每256步及最终2875步保存small bank、按名称及完整AdamW状态、Python/NumPy/CPU/CUDA RNG、
完成更新/数据位置、注册/源码/数据/parent绑定与receipt/report前缀哈希；独立checkpoint sidecar。
保存状态供将来人工恢复诊断，目前不自动恢复、不提供已执行的重跑机会。

两组成功退出各自真实receipt后才联合seal并CPU审计。审计检查两组全部targets/loss、冻结bank、
optimizer每步递增、strict快照、checkpoint一致性、真实forward计数和GPU/显存边界后才评分。
审计失败单独记录CPU_AUDIT_FAILED，保留worker退出成功证据，不伪造模型分数。

## 全轮预算及门槛

5750 updates；183998 exposures/backwards/training LM forwards；9132 generations
（两组各baseline+final）；193130 Stage2 forwards；generation LM forwards≤876672。
预算包含额外一组baseline，不能按串行6849条预算启动双卡版本。

候选相对共同baseline及control均需：overall macro/micro不降、Plant primary至少+.02、
Plant short不降、每个CDDM task下降≤.02。全通过也不自动晋级/合并。
一个固定seed、已消费Dev，只作探索；稳定改进需另注册多seed和独立确认，不宣称SOTA。

99项相关CPU检查通过：包括真实小模型AdamW/部分累积/恢复checkpoint、跨卡baseline拒绝、
真实双子进程正常/失败/超时/启动失败/基线不一致终止、CPU审计拒绝后状态区分，
原目标/冻结/strict策略回归。完整CI未核验，完整GPU运行效果待执行。

运行入口：`python -u -m scripts.run_agrimoe_lora_scale_v1 --mode run --config ... --config-sha256 ...`。
具体提交、SHA和启动记录冻结后追加；运行时不得修改scripts/agrimoe/tests源码树。

## 启动记录

北京时间2026-11-05 11:48:19已启动两个worker。控制器PID325392；
GPU0/control PID332586，GPU1/candidate PID332587。
源码提交`f90597f`，tree SHA `1ab772e883549ea12b3a0d453bc41471431b5d0ae1847dda58246b29c0d85bae`；
运行注册SHA `e0ae50a9e1f7cabb7499f885b40c5b145f7b699b8143e0eaaef9ec7c20a2764d`；
控制计划SHA `94dbf6e775e5ab2856ab862fe624faed343fd53444f73aa60cb8d2e427fea30f`。
已核实两进程CUDA_VISIBLE_DEVICES分别绑定正确UUID，CUBLAS=:4096:8；
初始加载日志均正常，先基线、屏障通过后训练。完整运行/效果/审计待完成，不预填通过。
本启动记录之后不得编辑活动源码。
两张卡实际setup快照均已核实strict策略（math SDPA、关闭flash/mem-efficient/TF32、
strict deterministic与CUBLAS=:4096:8）；完整初始模型指纹相同。正在训练前baseline阶段。

## 完成结果（2026-11-06）

两组实际退出码均为0；每组完成2875次更新、91999条训练曝光和2283条最终Development生成。
control用时70493.39秒，candidate用时70459.30秒，约19小时35分钟；
两组receipt于北京时间07:23:14落盘，联合CPU审计于07:26:20完成，状态`CPU_AUDIT_PASS`。
注册、联合/worker/training seals及final checkpoint哈希已复核；不重跑或覆盖原审计。

下表为预注册primary（百分数）：generation用Token F1，short用task correctness；
总体宏按dataset×task聚合，CDDM/Plant按各自样本聚合，不能将此表全部称作Token F1。

|指标|共同训练前基线|control：旧12k Plant重复至80k|candidate：80k不同Plant图像|
|---|---:|---:|---:|
|总体宏primary|57.06|64.27|60.45|
|总体micro primary|56.71|64.04|60.18|
|CDDM primary / Token F1|69.88|68.68|68.47|
|Plant primary|43.88|59.54|52.11|
|Plant短答案准确率|60.47|68.85|57.85|

control相对基线总体宏+7.21pp、Plant+15.65pp、短答案+8.38pp；
candidate分别+3.39pp、+8.22pp、-2.62pp。candidate相对control总体宏-3.81pp、
Plant-7.43pp、短答案-10.99pp，本轮不支持扩大不同Plant图像覆盖优于重复旧池。
两组最后100次更新平均总loss为control 0.671832、candidate 0.620032；
训练loss更低没有转化为更好的Development结果。
按每次optimizer update内部micro loss均值，control最低0.290759（update1136），
candidate最低0.283672（update2852）；最后一步分别0.759902/0.642681。
这些是CE+.1语义项的总训练loss；不同batch难度会造成波动，单步最低值不代表稳定收敛下限。

候选的10项注册检查仅3项通过：对基线的overall macro/micro不降及Plant至少+2pp。
相对基线短答案退化，CDDM task0/task5分别-2.87/-3.15pp；
相对control五项均失败。control对基线CDDM task2/task5也分别-2.25/-3.95pp，
不能仅凭总体提升将control晋级。

决定：`rejected`，`registered_checks_pass=false`，不晋级、不自动合并或追加训练。
实际总预算5750次更新、183998次backward/training LM forward、9132次生成、
193130次Stage2 forward、222039次generation LM forward，均在注册范围内。
一个seed、已消费Dev，token/FLOPs不匹配；未新增感知近重复审计，无独立确认/SOTA结论。
结果摘要及源产物哈希见
`experiment_results/agrimoe_lora_data_scale_20261105_gpu01_v1_result.json`。
