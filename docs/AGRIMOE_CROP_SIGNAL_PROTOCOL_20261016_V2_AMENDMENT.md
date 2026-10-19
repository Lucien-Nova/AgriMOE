# Crop signal 候选原始写法修订：首次forward前

原协议 `AGRIMOE_CROP_SIGNAL_PROTOCOL_20261016.md` 的数据、预算、推理条件及解读边界保持不变，
仅替换“每entity4条原答案须完全相同”这一候选构造条件。

原v1 CPU prepare在任何GPU forward及创建输出目录前停止：PlantExpert的cherry、litchi、orange
原Train标签分别有首字母大小写变体。失败日志保留，不将其描述为失败训练或损坏类别。

v2每source/literal entity的4条固定Train记录，按 `sha256(seed, sample_id)` 最小者选取一条，
直接使用该条原答案作为候选；记录donor_id和所有原答案变体。不得按模型输出或损失选写法。
不改Train/probe正标签，不增加alias，不重选80条数据，不读取Dev答案；候选仍为8个entity。
物种词token概率受原始大小写与token长度影响，完整记录，不将其冒充校准物种概率。

入口为 `scripts/diagnose_agrimoe_crop_signal_v2.py`，注册和输出独立使用20261016_v2，
保留v1协议、源码和注册。无forward失败或GPU重跑。
