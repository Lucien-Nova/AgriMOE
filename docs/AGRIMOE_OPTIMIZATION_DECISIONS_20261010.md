# 已完成确认、调优与下一步决策（2026-10-10）

## 状态边界

本记录依据实际完成报告，不以脚本准备/测试通过冒充实验完成。
正式AgriMoE三seed与5个注册外部基线正式比较已经完成；原正式模型未替换。
整体Goal未完成，下一轮匹配公开路由对照尚未执行。

## Native Dense+LoRA确认：拒绝晋级

四臂各400条已完成，seal/SHA核验通过，references在seal后读取。
native semantic macro=0.763333；adapted=0.736667，delta=-0.026667。
paired 95% CI=[-0.063333,0.013333]，p=0.181909。
图像依赖控制通过，但增益、bootstrap低界及taskwise非劣失败。
不得称为最终AgriMoE；不得用当前400条选择新prompt/parser/checkpoint/参数。
报告SHA256：`4f8b69d06902166e19df02913b1c02ff85ba9ab259adb9f09569d9689015e24d`。

## 正式3B线warmup诊断：不扩大预算

control和warmup8各32updates、4096exposures、相同256calibration；fresh optimizer，
相同epoch1参数、相同数据顺序；所有32step三role梯度/真实更新有限且非零。
control macroF1=0.346519；warmup8=0.350368，delta=+0.003849。
初始8step最大norm从7.720918到7.369699；两臂clip_frequency_all32=1。
诊断非劣门槛通过，但+0.01继续门槛未达，因此不追加全量warmup、不promote。
只有1seed/短预算，没有样本级paired CI，不得称为显著改善。
语义路由scale在本pilot仍为0（global progress0.250..0.291，semantic start0.6）。
比较SHA256：`f2d93dd46b3a0a5e832617233012ec1fcc9803a20f7f3b3442325872e11e047b`。

首次warmup v1为0-update资源UUID表示错误；失败目录保留。
v2只修复_CUuuid到GPU-UUID的表示，未改变数据/预算/LR；实际两臂已完成。

## 既有开发修复不是待重跑实验

repair v1/v2已经完成。v2全2283 Development macro tokenF1从0.519407到0.526519，
但属于Post-Test exploratory续训，不是相同预算正式替换，也不能与当前256子集直接排名。
不重跑这些旧产物，不把其结果偷偷升级成正式Test结论。

## 下一项有界实验

拟议Dense/token-only/public-semantic三臂，固定common epoch1 MoE bridge-alignment parent；
相同32update/4096Train/256calibration，fresh optimizer，禁用答案派生crop/disease路由输入。
两MoE臂noise0一致，public-semantic前8步启用公开task/visual路由，Dense实际shared-FFN。
共用parent的短续训不是从零全量Dense对照；参数量差异必须报告。
必须先实现/测试/注册真实入口，不能把本记录当作已运行。
拟议继续门槛：semantic对dense和token均至少+0.02，并检查taskwise最大回退0.02。
任何通过后选出的新候选仍需新的未触碰独立确认；原400确认永久不用于扫描。

## 证据包

`outputs/agrimoe_paper_evidence_20261010_v2/evidence.json`
SHA256：`dfcde11aa274c79abd93e86a3926cb9b6693c0586adcfb55b666dab26a627c46`。
`outputs/agrimoe_paper_evidence_20261010_v2/RESULTS.md`。
包含模型分线、共享/分段硬件、预算审计、负结果、不确定性与缺口。
不宣称SOTA、不promote、不声明Goal完成。
