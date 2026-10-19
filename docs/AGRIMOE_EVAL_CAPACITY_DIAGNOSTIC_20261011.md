# 2026-10-11 eval capacity契约诊断

仅使用2维hidden、CPU合成router，不构建语言模型、不使用任何数据集、不训练。
原被冻结semantic_revision2/qwen/bridge源码未修改。

## 可复现事实

Revision2SemanticRouter.forward无training guard，eval也capacity裁剪。
4experts/top2/cf1.25：单tokenB1 cap=ceil0.625=1，不丢弃；B4 cap=ceil2.5=3，
四样本同路由时drop25%，一个样本两条route都被移除。
cf2.0：capacity>=token_count，B1/B4都不丢弃，合成权重batch不变。
回归：tests/test_moe_eval_capacity_contract.py，两项CPU测试通过。

## 边界与下一验证

这证明算法在该合成条件存在batch相关drop，不证明真实样本全部差异都由capacity造成。
Dense没有MoE也仍有left-vs-single差异，数值/其他batch因素不能排除。
数学上cf>=num_specialists/top_k足以让每expert容纳全部token，作为eval no-drop规范。
新canonical固定开发协议包含public语义、答案schema、leftpad和eval no-drop，
三模型各一次256Development；不在calibration扫描factor，不把旧正式Test重算。
training capacity1.25保持原样，weights不更新，新的执行政策必须单独注册。
结果只能解释整套契约修订，不能将全部收益归于某一个模块或宣称SOTA。
