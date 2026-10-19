# AgriMoE 视觉链路与候选评分契约检查

日期：2026-10-13。状态：修复正确性已验证；没有新增训练或性能结果。

## 确定复现的两个问题

### 1. 左 padding 与首 token 候选评分不兼容

`qwen_bridge.py` 的 `score_candidate_first_tokens` 使用 `attention_mask.sum(1)-1`
选择最后位置。它适用于紧凑右padding；安装 `install_generation_repair` 后，
无答案输入改成左padding，变长batch的短样本因此读取错误位置。
真实原packer/scorer配合确定性decoder的fixture复现了A/B排序翻转。

独立修复：`agrimoe/models/language/qwen_candidate_padding_v1.py`。
只在首token候选评分期间把已有packer的有效tokens重新紧凑右padding，复用原评分、
候选校验及router，finally恢复原packer。生成、teacher-forced训练及全答案评分不改。
测试覆盖真实tiny Qwen批量/单样本评分一致、state_dict不变、幂等、异常清理。

**影响边界**：候选评分API；不能解释上一轮仅greedy生成的Calibration成绩。
不修改历史正式W24/W28 evaluator，不重跑它们的正式结果。

### 2. 被mask的视觉NaN可污染反向梯度

原 `MultimodalProjector` 先投影所有tokens，最后清零padding。无效槽含NaN时，
前向输出表面有限，但反向参数梯度非有限。无效槽ID若越界也可在查embedding时抛错，
尽管有效位置ID检查已经通过。

独立修复：`agrimoe/models/fusion/projector_masked_v1.py`。
在进入非线性层/embedding前清零无效tokens和无效ID；有效非有限tokens明确拒绝，
有效越界ID继续由原实现拒绝，不默默修正有效数据。安装不增加模块/参数/buffer。
测试证明修复后的有效输出及参数梯度与干净输入一致，padding梯度有限且为0。

**影响边界**：正常collator通常采用零tokens/-1 IDs填充，目前未证明真实缓存触发该问题。
这是一项确定的边界正确性防护，不是已发现训练数据坏掉或主要性能瓶颈。

## 视觉链路排查与限制

- 原视觉全padding、query全padding有显式拒绝；不改这些检查。
- pooled_query按有效query均值；bridge在送decoder前筛除无效query槽。
- sequence超过上限抛错；没有发现此路径静默截掉视觉前缀。
- 直接FixedQueryFormer若输入无效NaN槽会非有限，但正常Stage2 projector前向会清零；
  不把这种绕过projector的调用当作生产Stage2前向泄漏。
- 新完整链路fixture使用真实Stage2QueryModel、Stage2TrainingModel和tiny Qwen，
  验证语言loss对有效视觉tokens、视觉projector、learnable queries、output projection、
  bridge projection都有有限非零梯度；无效槽梯度为0。
- 这是随机tiny模型和合成输入，不是对冻结3B checkpoint实际视觉使用程度的证明。
- 没有读取真实Train/Calibration缓存或Native references，没有optimizer update，
  没有新的F1、独立确认、Test或SOTA结果。上一轮0.412925开发分数保持原含义。

## 验证与工程事件

最终回归：37 passed，1 skipped，14条依赖弃用warning。
最终命令强制CPU，CUDA专项测试因不可见CUDA跳过：

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
/home/remote/anaconda3/envs/GFM/bin/python -m pytest -q \
  tests/test_visual_decoder_chain_v1.py tests/test_projector_masked_v1.py \
  tests/test_qwen_candidate_padding_v1.py tests/test_query_former.py \
  tests/test_stage2_model.py tests/test_vision_language.py \
  tests/test_agrimoe_development_repair.py tests/test_qwen_bridge_regularizer_v1.py
```

早期候选fixture缺LM.config；完整链路fixture缺sample_ids，已修正fixture。
完整链路首轮失败log/XML保留，没有失败生产训练或自动重训。
前一轮未显式隐藏CUDA的联合回归运行了旧QueryFormer中的一个tiny GPU测试；
它使用合成张量、没有优化器更新或真实数据。之后强制隐藏CUDA，不冒称全部回归均CPU。

新增文件仅为两项opt-in修复、三份测试和本报告。封存实现、旧注册、权重与预测不改。
输出：`outputs/agrimoe_visual_contract_audit_20261013_v1/`，含测试、资产核验与证据manifest。

## 后续决策

没有证据证明这两项缺陷触发了当前greedy/正常padding实验，因此不为它们重跑训练。
后续应单独注册**冻结checkpoint、零更新**的真实开发视觉链路诊断：
在同一已消费cohort上比较正确/零/错视觉各阶段表示变化、前缀范数及梯度，
同时检查答案模式与生成契约，区分“视觉信息不足”“桥接退化”“decoder忽略前缀”。
先定位可复现生产缺陷，再决定修复对照；现阶段不能宣称找到了视觉弱收益的根因。
既有103/256开发cohort不能作为新的独立确认，正式Test不用来选方案。
