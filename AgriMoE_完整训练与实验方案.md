# AgriMoE 完整训练流程与实验设计方案

> **目标**：围绕 RGB、高光谱（HSI）、多光谱（MSI）农业数据，构建一个具备光谱保持预训练、农业语义动态查询和语义条件化专家路由能力的多任务视觉语言模型，并通过系统的对比实验、消融实验、鲁棒性实验和可解释性分析验证三个核心创新点。

---

## 1. 研究目标与核心问题

AgriMoE 面向以下四类农业任务：

1. **农业目标或作物分类**：识别作物类别、地物类别、病害类别或虫害类别。
2. **农业图像描述**：生成包含作物、器官、症状、环境和空间关系的描述。
3. **长势评估**：预测生育阶段、植被活力、冠层覆盖、胁迫状态或产量相关指标。
4. **病虫害诊断**：识别病虫害类型、症状、受害部位，并生成诊断或管理建议。

模型拟解决三个核心问题：

- **问题 1：多模态视觉预训练是否会破坏高光谱的连续光谱信息？**
- **问题 2：固定 Query 是否能同时适应分类、描述、长势和病虫害等差异明显的任务？**
- **问题 3：普通 MoE Router 仅依赖 token 特征时，能否形成稳定且可解释的农业能力专家？**

对应三个核心贡献：

### Contribution 1：光谱保持的多模态预训练

通过掩码重建、光谱角约束和跨模态对比学习，学习 RGB—HSI—MSI 的一致表征，同时尽量保留高光谱曲线的物理结构。

### Contribution 2：农业语义 Query-Former

利用任务语义、农业概念语义和输入问题构建动态 Query，从视觉表示中选择与当前任务相关的模态、区域和光谱信息。

### Contribution 3：语义条件化 MoE 路由

利用任务语义、农业概念语义、模态标识和视觉 token 共同控制专家激活，使空间、光谱、跨模态和推理能力形成专业化分工。

---

## 2. 总体训练路线

建议采用 **五阶段训练**，而不是将所有模块从头联合训练。

```text
Stage 0  数据审计与统一格式构建
   ↓
Stage 1  光谱保持的多模态视觉预训练
   ↓
Stage 2  农业语义 Query-Former 预热与对齐
   ↓
Stage 3  语义条件化 MoE 初始化与专家分化
   ↓
Stage 4  农业多任务联合指令微调
   ↓
Stage 5  鲁棒性强化与可选偏好对齐
```

其中：

- Stage 1 重点验证 Contribution 1；
- Stage 2 重点验证 Contribution 2；
- Stage 3—4 重点验证 Contribution 3；
- Stage 5 不是论文主贡献的必要条件，可根据时间和资源决定是否执行。

---

# 3. 数据组织方案

## 3.1 数据集与用途映射

| 数据类型 | 推荐数据集 | 主要用途 | 对应贡献 |
|---|---|---|---|
| 农业高光谱 | WHU-Hi 系列 | HSI 掩码重建、光谱角约束、作物分类 | C1 |
| 配准 RGB—MSI | 水稻杂草 RGB—MSI 数据 | 真实跨传感器对齐与对比学习 | C1 |
| 多阶段 RGB—MSI | 水稻多生育期数据 | 长势、生育阶段、时序变化 | C1/C2 |
| RGB—NIR 航空农业 | Agriculture-Vision | 农田异常、空间区域建模 | C1/C3 |
| 多时相多传感器 | SICKLE | 物候、长势、产量、多传感器路由 | C2/C3 |
| 农业病害 VQA | CDDM | 病害、症状、描述和管理知识 | C2/C3 |
| 植物诊断 VQA | PlantExpertVQA | 症状定位、诊断、因果和反事实推理 | C2/C3 |
| 农业指令数据 | AgroInstruct | 描述、多轮问答和指令跟随 | C2/C3 |
| 农业遥感评测 | AgroMind | 空间理解、场景推理、多任务评测 | C3 |
| 遥感 VQA | EarthVQA | 计数、空间关系和场景推理 | C3 |
| 农业知识评测 | AgMMU / AgBase | 农业知识和专家推理评测 | C2/C3 |

> 注意：在正式实验前，需要再次核验每个数据集的下载状态、使用许可、标注质量和训练/测试划分要求。

---

## 3.2 统一样本格式

不同数据集应转换为统一的 JSONL 或 Parquet 格式。推荐样本结构如下：

```json
{
  "sample_id": "dataset_xxx_000001",
  "source_dataset": "CDDM",
  "modalities": {
    "rgb": "path/to/rgb.png",
    "hsi": null,
    "msi": null,
    "nir": null,
    "sar": null
  },
  "task": "disease_diagnosis",
  "task_family": "disease",
  "crop": "wheat",
  "organ": "leaf",
  "concepts": [
    "white_powdery_spots",
    "fungal_disease",
    "leaf_surface"
  ],
  "question": "What disease is visible on the leaf?",
  "answer": "Powdery mildew.",
  "label": "powdery_mildew",
  "continuous_target": null,
  "region_annotation": null,
  "sensor_metadata": {
    "sensor": "unknown",
    "bands": null,
    "wavelengths": null,
    "acquisition_time": null
  }
}
```

统一格式必须显式保存：

- 数据集来源；
- 模态类型；
- 任务类型；
- 农业概念；
- 空间尺度；
- 传感器或波段元信息；
- 是否为真实配对模态；
- 是否为 HSI 派生的伪 RGB/MSI。

---

## 3.3 HSI 派生 RGB/MSI 的构造

对于 WHU-Hi 等只有高光谱立方体的数据，可利用波段选择或传感器响应函数生成：

```text
HSI cube
 ├─→ pseudo-RGB
 └─→ pseudo-MSI
```

建议同时保留两种构造方式：

1. **简单波段选择**：选择近似 R、G、B 波段；
2. **响应函数积分**：根据目标传感器光谱响应函数加权积分。

论文中必须明确写为：

- HSI-derived RGB；
- HSI-derived MSI；
- sensor-response-simulated modalities。

不能将其称为真实独立传感器同步采集数据。

---

## 3.4 数据划分原则

必须避免空间、地块、时间和同源图像泄漏。

### 高光谱农业数据

优先按以下层级划分：

1. 地块级；
2. 飞行区域级；
3. 空间块级；
4. 最后才是随机 patch 级。

### 病害近景数据

优先按以下层级划分：

1. 原始图像来源；
2. 植株或叶片实例；
3. 拍摄批次；
4. 数据集官方划分。

### 长势与时序数据

需要同时报告：

- 随机地块划分；
- 跨时间测试；
- 跨地点测试；
- 可选跨品种测试。

### 建议固定三套测试集

1. **In-domain Test**：同数据集未见样本；
2. **Cross-domain Test**：新地点、新传感器或新数据集；
3. **Missing/Corrupted Modality Test**：缺失或受噪声影响的模态。

---

# 4. 模型结构建议

## 4.1 视觉输入编码

每种模态分别执行 Patch Embedding，并加入：

- Spatial Position Embedding；
- Modality Type Embedding；
- Sensor Embedding；
- Spectral Band Embedding；
- 可选 Scale Embedding。

推荐保留独立模态 token，不要一开始就直接拼成单一图像张量。

```text
RGB → RGB Patch Embedding ┐
HSI → HSI Patch/Band Embedding ├→ Visual Encoder → Modality Alignment
MSI → MSI Patch Embedding ┘
```

---

## 4.2 农业语义模块

语义模块由三部分构成：

1. **Task Semantic Encoder**：编码分类、描述、长势、病害等任务信息；
2. **Agricultural Concept Bank**：编码作物、器官、症状、病害、物候、光谱属性等概念；
3. **Dynamic Query Generator**：根据任务、问题和概念生成 Query。

动态 Query 可写为：

\[
Q_{dyn}=f_{q}(E_{task}, E_{concept}, E_{text}, Q_{learnable})
\]

其中：

- \(E_{task}\)：任务语义；
- \(E_{concept}\)：农业概念语义；
- \(E_{text}\)：问题或指令语义；
- \(Q_{learnable}\)：通用可学习 Query。

---

## 4.3 语义条件化 Router

Router 输入推荐为：

\[
r_i = [h_i; E_{task}; E_{concept}; E_{modality}]
\]

路由概率为：

\[
p_i = \operatorname{Softmax}(W_r r_i)
\]

Top-k 专家输出为：

\[
y_i = E_{shared}(h_i)+
\sum_{j\in \operatorname{TopK}(p_i)}p_{ij}E_j(h_i)
\]

推荐专家集合：

- Shared Expert；
- Spatial Expert；
- Spectral Expert；
- Cross-Modal Expert；
- Reasoning Expert。

第一版建议：

- 专家总数：5；
- 每个 token 激活：Shared + Top-2 专业专家；
- Router capacity factor：1.25；
- Router jitter/noise：仅训练早期使用；
- MoE 层比例：先在最后 1/3 Transformer Block 中替换，避免全层 MoE 带来训练不稳定。

---

# 5. Stage 0：数据审计与预处理

## 5.1 数据审计内容

对每个数据集建立数据卡：

- 样本数量；
- 模态数量；
- 空间分辨率；
- 波段数量与波长；
- 标注类型；
- 类别分布；
- 任务类型；
- 是否像素级配准；
- 是否具有时间信息；
- 数据许可；
- 官方划分。

## 5.2 必须完成的检查

- 删除重复图像和近重复图像；
- 检查训练集与测试集图像哈希；
- 检查同一叶片不同裁剪是否跨集合；
- 检查 HSI 中异常波段、全零波段和坏线；
- 统一波长排序和波段维度；
- 记录 RGB/MSI/HSI 是否真实配准；
- 对生成文本进行低质量、矛盾和幻觉过滤。

## 5.3 输出物

```text
data/
├── metadata/
│   ├── dataset_cards/
│   ├── class_statistics.json
│   └── modality_statistics.json
├── processed/
│   ├── stage1_pretrain.jsonl
│   ├── stage2_semantic.jsonl
│   ├── stage3_moe.jsonl
│   └── evaluation.jsonl
└── splits/
    ├── train.json
    ├── val.json
    └── test.json
```

---

# 6. Stage 1：光谱保持的多模态预训练

## 6.1 训练目标

Stage 1 训练以下模块：

- 模态 Patch Embedding；
- 视觉编码器；
- Modality Alignment + Fusion；
- Lightweight Transformer Decoder。

暂不训练 LLM、完整 Query-Former 和 MoE Router。

---

## 6.2 掩码策略

### RGB

- 随机 patch mask；
- block mask；
- 颜色通道扰动；
- 局部遮挡。

### HSI

- Spatial Patch Mask；
- Spectral Band Mask；
- Spectral Span Mask；
- Joint Spatial–Spectral Mask。

### MSI

- Patch Mask；
- Band Mask；
- Modality Dropout。

建议训练时混合使用：

| 掩码类型 | 初始概率 |
|---|---:|
| 空间 patch mask | 0.40 |
| 连续波段 mask | 0.20 |
| 随机波段 mask | 0.15 |
| 整体模态 dropout | 0.10 |
| 无遮挡样本 | 0.15 |

---

## 6.3 损失函数

### 6.3.1 掩码重建损失

\[
\mathcal{L}_{rec}=
\sum_{m\in\{RGB,HSI,MSI\}}
\omega_m\left\|\hat X_m-X_m\right\|_1
\]

也可在 RGB 上使用 L1 + SSIM，在 HSI 上使用 L1/MSE。

### 6.3.2 光谱角损失

\[
\mathcal{L}_{SAM}=
\frac{1}{N}\sum_{i=1}^{N}
\arccos
\frac{\hat x_i^\top x_i}
{\|\hat x_i\|_2\|x_i\|_2+\epsilon}
\]

SAM 只对 HSI 或具备足够波段的 MSI 使用。

### 6.3.3 跨模态对比损失

对于真实配对或 HSI 派生的同区域模态：

\[
\mathcal{L}_{cmc}=
-\log
\frac{
\exp(\operatorname{sim}(z_i^a,z_i^b)/\tau)
}{
\sum_j\exp(\operatorname{sim}(z_i^a,z_j^b)/\tau)
}
\]

正样本必须来自同一空间区域，不能跨数据集随意配对。

### 6.3.4 可选分类辅助损失

对于有作物或地物标签的样本：

\[
\mathcal{L}_{cls}=
-\sum_c y_c\log \hat y_c
\]

### 6.3.5 Stage 1 总损失

\[
\mathcal{L}_{stage1}=
\lambda_{rec}\mathcal{L}_{rec}
+\lambda_{sam}\mathcal{L}_{SAM}
+\lambda_{cmc}\mathcal{L}_{cmc}
+\lambda_{cls}\mathcal{L}_{cls}
\]

初始建议：

```yaml
lambda_rec: 1.0
lambda_sam: 0.2
lambda_cmc: 0.1
lambda_cls: 0.2
```

权重需要通过验证集调节，不能直接作为最终值固定。

---

## 6.4 推荐训练配置

```yaml
optimizer: AdamW
learning_rate: 1.0e-4
min_learning_rate: 1.0e-6
weight_decay: 0.05
scheduler: cosine
warmup_ratio: 0.05
epochs: 100-200
precision: bf16
clip_grad_norm: 1.0
ema: optional
```

建议采用模态平衡采样，避免 RGB 数据量远大于 HSI/MSI 后模型忽略光谱模态。

---

## 6.5 Stage 1 验证指标

### 重建指标

- RGB：PSNR、SSIM、LPIPS；
- HSI/MSI：SAM、RMSE、ERGAS、PSNR；
- 被遮挡区域和全图指标分别报告。

### 表征指标

- Linear Probe Accuracy；
- k-NN Accuracy；
- RGB↔HSI、RGB↔MSI 跨模态检索 R@1/R@5；
- 不同模态特征的 CKA 或余弦相似度。

### 下游快速验证

冻结视觉编码器，仅训练轻量分类头：

- WHU-Hi 作物分类；
- Agriculture-Vision 异常分类/分割；
- 水稻长势阶段分类。

---

# 7. Stage 2：农业语义 Query-Former 训练

## 7.1 训练目标

Stage 2 重点训练：

- Task Semantic Encoder；
- Agricultural Concept Bank；
- Dynamic Query Generator；
- Query-Former；
- Multimodal Projector；
- 可选 LLM LoRA。

视觉编码器先冻结，训练稳定后只解冻最后若干层。

---

## 7.2 语义标签构造

每个样本尽量构造以下语义：

```text
Task: disease_diagnosis
Crop: wheat
Organ: leaf
Symptom: white powdery spots
Disease: powdery mildew
Spectral concepts: chlorophyll, water content
Spatial concepts: upper-left, overlap, lesion region
```

概念来源包括：

- 数据集原始标签；
- 问题和答案中的实体；
- 农业术语词典；
- 人工审核后的自动抽取；
- 遥感指数与波段知识。

---

## 7.3 动态 Query 构造

推荐使用混合 Query：

\[
Q=[Q_{learnable};Q_{task};Q_{concept};Q_{text}]
\]

其中：

- \(Q_{learnable}\)：通用 Query；
- \(Q_{task}\)：任务条件 Query；
- \(Q_{concept}\)：农业概念 Query；
- \(Q_{text}\)：问题语义 Query。

推荐初始 Query 数量：

```yaml
learnable_queries: 16
task_queries: 4
concept_queries: 8
text_queries: 4
total_queries: 32
```

---

## 7.4 Stage 2 损失函数

### 7.4.1 语言生成损失

\[
\mathcal{L}_{lm}=-\sum_t\log p(y_t|y_{<t},V,Q)
\]

### 7.4.2 视觉—文本对齐损失

\[
\mathcal{L}_{vtc}=\operatorname{InfoNCE}(z_{visual},z_{text})
\]

### 7.4.3 概念预测损失

对于多标签农业概念：

\[
\mathcal{L}_{concept}=\operatorname{BCE}(\hat c,c)
\]

### 7.4.4 任务预测辅助损失

\[
\mathcal{L}_{task}=\operatorname{CE}(\hat t,t)
\]

### 7.4.5 可选区域监督损失

若存在框、掩码或空间区域标签，可对注意力图施加区域监督：

\[
\mathcal{L}_{region}=1-\operatorname{IoU}(A_{query},M_{gt})
\]

### 7.4.6 Stage 2 总损失

\[
\mathcal{L}_{stage2}=
\mathcal{L}_{lm}
+\alpha\mathcal{L}_{vtc}
+\beta\mathcal{L}_{concept}
+\gamma\mathcal{L}_{task}
+\delta\mathcal{L}_{region}
\]

初始建议：

```yaml
alpha_vtc: 0.1
beta_concept: 0.2
gamma_task: 0.1
delta_region: 0.1
```

---

## 7.5 两步训练策略

### Stage 2A：语义模块预热

冻结：

- 视觉编码器；
- LLM 主体。

训练：

- Query-Former；
- 语义模块；
- Projector；
- LLM LoRA。

推荐：5—10 个 epoch。

### Stage 2B：视觉语义联合微调

解冻：

- 视觉编码器最后 2—4 层；
- Modality Alignment 模块。

推荐较小学习率：

```yaml
lr_query_former: 5.0e-5
lr_semantic_module: 1.0e-4
lr_projector: 1.0e-4
lr_visual_unfrozen: 1.0e-5
lr_lora: 2.0e-5
```

---

## 7.6 Stage 2 验证内容

- 不同任务下 Query 的模态注意力分布；
- 不同农业概念下 Query 的区域响应；
- HSI 波段注意力是否与任务相关；
- 固定 Query 与动态 Query 的性能差异；
- 删除任务语义或概念语义后的性能下降；
- 文本、任务和概念冲突时模型如何选择。

---

# 8. Stage 3：语义条件化 MoE 训练

## 8.1 MoE 初始化

不建议直接随机初始化所有专家。推荐：

1. 先训练一个 Dense Transformer Block；
2. 将 Dense FFN 权重复制到多个专家；
3. 对各专家加入小幅独立扰动；
4. 初始化 Router 接近均匀分布；
5. 前若干步限制 Router 学习率或冻结 Router。

这样能降低训练初期的专家塌缩。

---

## 8.2 Router 条件输入

Router 条件包括：

```text
Token feature
Task embedding
Agricultural concept embedding
Modality embedding
Optional sensor/scale embedding
```

建议进行 LayerNorm 后再拼接，避免不同嵌入尺度差异过大。

---

## 8.3 MoE 训练损失

### 8.3.1 主任务损失

\[
\mathcal{L}_{main}
=\sum_t w_t\mathcal{L}_t
\]

### 8.3.2 Load Balance Loss

\[
\mathcal{L}_{balance}
=E\sum_{e=1}^{E}f_e p_e
\]

其中：

- \(f_e\)：专家实际接收 token 比例；
- \(p_e\)：Router 分配给专家的平均概率。

### 8.3.3 Router Z-Loss

\[
\mathcal{L}_{z}
=\frac{1}{B}\sum_i
\left(\log\sum_e\exp(r_{ie})\right)^2
\]

用于控制 Router logits 过大。

### 8.3.4 可选专家差异损失

可对不同专家输出使用低权重去相关约束：

\[
\mathcal{L}_{div}
=\frac{1}{E(E-1)}
\sum_{i\neq j}
\operatorname{cos}(o_i,o_j)
\]

此项要谨慎使用，权重过大会强行制造无意义差异。

### 8.3.5 Stage 3 总损失

\[
\mathcal{L}_{stage3}
=\mathcal{L}_{main}
+\lambda_b\mathcal{L}_{balance}
+\lambda_z\mathcal{L}_{z}
+\lambda_d\mathcal{L}_{div}
\]

初始建议：

```yaml
lambda_balance: 0.01
lambda_z: 0.001
lambda_diversity: 0.001
```

---

## 8.4 Router 预热策略

### 前 5% 训练步

- Router 接近均匀；
- Router 学习率较低；
- 使用较强 load balance；
- 允许少量 router noise。

### 中间 80% 训练步

- 正常 Top-2 路由；
- 逐步降低 balance loss；
- 开始观察任务—专家对应关系。

### 最后 15% 训练步

- 关闭或降低 router noise；
- 稳定路由；
- 进行专家利用率和性能联合选择。

---

## 8.5 专家分化验证

需要证明专家不是形式上的不同名称，而是出现了可测量的能力差异。

建议报告：

- 每个任务的专家激活比例；
- 每个模态的专家激活比例；
- 每类农业概念的专家激活比例；
- Expert Load 的均值、方差和变异系数；
- Task–Expert Mutual Information；
- Modality–Expert Mutual Information；
- 删除某个专家后的任务性能变化；
- 专家交换或打乱后的性能变化。

---

# 9. Stage 4：农业多任务联合指令微调

## 9.1 统一任务模板

### 分类

```text
Instruction: Identify the crop or agricultural category in the image.
Answer format: class name only.
```

### 图像描述

```text
Instruction: Describe the crop, visible symptoms, growth condition, and surrounding agricultural scene.
```

### 长势评估

```text
Instruction: Assess the crop growth condition based on the available visual and spectral evidence.
Answer format: stage / vigor / stress / evidence.
```

### 病虫害诊断

```text
Instruction: Identify the likely disease or pest, describe the visible evidence, and provide a concise diagnosis.
```

---

## 9.2 多任务采样

不建议简单按照数据集规模采样，否则大规模病害数据会淹没光谱和长势任务。

推荐分层采样：

```text
先采样任务族
  ↓
再采样数据集
  ↓
再采样模态组合
  ↓
最后采样具体样本
```

初始任务比例可设为：

| 任务族 | 初始比例 |
|---|---:|
| 分类 | 25% |
| 描述 | 20% |
| 长势 | 20% |
| 病虫害 | 25% |
| 空间/综合推理 | 10% |

训练过程中根据验证集调整。

---

## 9.3 多任务损失

\[
\mathcal{L}_{multi}
=\sum_{t=1}^{T}w_t\mathcal{L}_t
\]

第一版建议使用固定权重，避免同时引入过多方法变量。若确实观察到明显任务冲突，再尝试：

- Uncertainty Weighting；
- GradNorm；
- PCGrad；
- Dynamic Weight Average。

多任务损失自适应不建议作为当前论文第四个主创新点。

---

## 9.4 LLM 训练方式

根据计算资源选择：

### 资源有限

- 冻结 LLM 主体；
- 训练 Projector、Query-Former、MoE 和 LoRA；
- LoRA 加在注意力和 FFN 层。

### 资源充足

- 先 LoRA；
- 再解冻 LLM 顶部若干层；
- 低学习率联合微调。

建议不要在早期就全参数微调 LLM，否则难以判断性能提升来自视觉模块还是语言模型记忆。

---

# 10. Stage 5：鲁棒性强化与可选对齐

## 10.1 模态鲁棒性训练

训练时随机执行：

- Missing RGB；
- Missing MSI；
- Missing HSI；
- 随机坏波段；
- 光谱噪声；
- 图像模糊；
- 小幅配准偏移；
- 不同空间分辨率；
- 传感器颜色偏移。

## 10.2 可选偏好对齐

若描述或诊断出现幻觉，可构造偏好对：

- 有视觉证据的回答；
- 无证据的过度诊断；
- 不确定时合理保守回答；
- 模态缺失时错误声称“由光谱可见”。

可使用 DPO 或基于规则的拒绝/置信度训练，但这不属于当前模型主线的必要组成部分。

---

# 11. 对比实验设计

对比实验必须控制：

- 相同训练数据；
- 相同视觉骨干；
- 相同 LLM；
- 相同训练步数或 token 数；
- 相近激活参数量；
- 相同评测划分。

---

## 11.1 单模态基线

| 编号 | 模型 | 输入 |
|---|---|---|
| B1 | RGB-only ViT + LLM | RGB |
| B2 | HSI-only Transformer + LLM | HSI |
| B3 | MSI-only Transformer + LLM | MSI |
| B4 | Best-single-modality oracle | 按任务选择最佳单模态 |

目的：证明多模态信息是否真正带来提升。

---

## 11.2 多模态融合基线

| 编号 | 方法 | 说明 |
|---|---|---|
| B5 | Early Fusion | 输入级拼接 |
| B6 | Feature Concatenation | 特征级直接拼接 |
| B7 | Late Fusion | 各模态独立预测后加权 |
| B8 | Cross-Attention Fusion | 无语义引导的跨模态注意力 |
| B9 | Gated Modality Fusion | 仅基于视觉特征的模态门控 |

目的：证明语义引导不是由普通融合机制替代即可获得。

---

## 11.3 Query-Former 基线

| 编号 | 方法 | Query 类型 |
|---|---|---|
| B10 | No Query-Former | 全部视觉 token 直接投影到 LLM |
| B11 | Fixed Learnable Query | 仅固定可学习 Query |
| B12 | Text-Conditioned Query | 仅问题文本引导 |
| B13 | Task-Conditioned Query | 仅任务语义引导 |
| B14 | Task + Concept Query | 任务与农业概念引导 |
| Ours-Q | Full Dynamic Query | 任务 + 概念 + 文本 +通用 Query |

---

## 11.4 MoE 基线

| 编号 | 方法 | Router 条件 |
|---|---|---|
| B15 | Dense Transformer | 无 MoE |
| B16 | Standard Token MoE | token 特征 |
| B17 | Task-Conditioned MoE | token + task |
| B18 | Modality-Conditioned MoE | token + modality |
| B19 | Task + Concept MoE | token + task + concept |
| Ours-M | Full Semantic MoE | token + task + concept + modality |

---

## 11.5 农业视觉语言模型对比

根据模型规模和可复现性选择若干公开农业或遥感视觉语言模型作为外部基线：

- 通用 LVLM；
- 农业专用 LVLM；
- 遥感专用 LVLM；
- 农业分类/病害专用模型；
- 光谱分类模型。

外部基线可直接使用官方权重做零样本或官方协议评测，但必须区分：

- 零样本；
- 统一数据微调；
- 官方结果引用。

不要将不同训练数据规模下的结果混为完全公平对比。

---

# 12. 消融实验设计

## 12.1 总体贡献消融

这是论文最重要的消融表。

| 实验 | 光谱预训练 | 语义 Query | 语义 MoE | 目的 |
|---|---:|---:|---:|---|
| A0 | × | × | × | 基础模型 |
| A1 | ✓ | × | × | 验证 C1 |
| A2 | ✓ | ✓ | × | 验证 C2 |
| A3 | ✓ | × | ✓ | 验证 C3 在无动态 Query 时的作用 |
| A4 | × | ✓ | ✓ | 验证 C1 是否必要 |
| Full | ✓ | ✓ | ✓ | 完整模型 |

建议同时报告：

- 平均多任务分数；
- 每类任务分数；
- 激活参数量；
- 训练与推理成本。

---

## 12.2 Contribution 1 消融

| 实验 | Reconstruction | SAM | Contrastive | 辅助分类 |
|---|---:|---:|---:|---:|
| C1-A | ✓ | × | × | × |
| C1-B | ✓ | ✓ | × | × |
| C1-C | ✓ | × | ✓ | × |
| C1-D | ✓ | ✓ | ✓ | × |
| C1-E | ✓ | ✓ | ✓ | ✓ |

附加消融：

- 随机波段 mask vs 连续波段 mask；
- 仅空间 mask vs 空间—光谱联合 mask；
- 真实 RGB—MSI 对比 vs HSI 派生模态对比；
- 无 Modality Embedding；
- 无 Sensor Embedding；
- 不同 mask ratio。

---

## 12.3 Contribution 2 消融

| 实验 | 通用 Query | Task | Concept | Text |
|---|---:|---:|---:|---:|
| C2-A | ✓ | × | × | × |
| C2-B | ✓ | ✓ | × | × |
| C2-C | ✓ | × | ✓ | × |
| C2-D | ✓ | × | × | ✓ |
| C2-E | ✓ | ✓ | ✓ | × |
| Full-Q | ✓ | ✓ | ✓ | ✓ |

附加消融：

- Query 数量：8/16/32/64；
- 概念库大小；
- 自动抽取概念 vs 人工标签概念；
- 任务语义使用自然语言 vs 离散 task ID；
- Query-Former 层数；
- 是否解冻视觉编码器；
- 是否使用区域监督。

---

## 12.4 Contribution 3 消融

### Router 条件消融

| 实验 | Token | Task | Concept | Modality |
|---|---:|---:|---:|---:|
| C3-A | ✓ | × | × | × |
| C3-B | ✓ | ✓ | × | × |
| C3-C | ✓ | × | ✓ | × |
| C3-D | ✓ | × | × | ✓ |
| C3-E | ✓ | ✓ | ✓ | × |
| Full-R | ✓ | ✓ | ✓ | ✓ |

### 专家配置消融

- 4、5、8 个专家；
- Top-1、Top-2、Top-3；
- 是否使用 Shared Expert；
- 仅后 1/3 层 MoE vs 全层 MoE；
- 专家同构 vs 能力先验命名；
- Dense 参数量匹配模型；
- 激活参数量匹配模型。

### Router 正则消融

- 无 balance loss；
- 无 z-loss；
- 无 router warmup；
- 无 noise/jitter；
- 固定路由；
- 打乱 task/concept/modality 条件。

---

## 12.5 多任务训练消融

- 单任务分别训练；
- 所有任务联合训练；
- 无任务均衡采样；
- 固定损失权重；
- 动态损失权重；
- 去掉某一任务，观察其他任务变化；
- 病害近景数据与遥感场景数据是否共同训练；
- 分尺度训练 vs 直接混合训练。

---

# 13. 鲁棒性实验

## 13.1 缺失模态

测试：

| 设置 | 可用模态 |
|---|---|
| R1 | RGB + HSI + MSI |
| R2 | RGB + HSI |
| R3 | RGB + MSI |
| R4 | HSI + MSI |
| R5 | RGB only |
| R6 | HSI only |
| R7 | MSI only |

报告完整模型与普通融合模型的性能下降比例。

---

## 13.2 光谱损坏

- 随机删除 10%、30%、50% 波段；
- 连续波段缺失；
- 高斯噪声；
- 坏线/条带噪声；
- 波长偏移；
- 光谱归一化误差。

指标：

- 下游任务性能；
- SAM；
- Router 是否减少 Spectral Expert 使用；
- 其他专家是否补偿。

---

## 13.3 配准误差

模拟 RGB 与 MSI/HSI 间：

- 1、2、4、8 pixel 平移；
- 小角度旋转；
- 不同缩放比例；
- 局部几何畸变。

验证动态 Query 和 Cross-Modal Expert 是否比直接拼接更稳健。

---

## 13.4 跨域泛化

- 跨地点；
- 跨作物；
- 跨传感器；
- 跨季节；
- 跨尺度；
- 叶片近景 → 无人机遥感；
- 无人机遥感 → 卫星遥感。

---

## 13.5 语义冲突实验

人为构造：

- 问题说“病害诊断”，但图像健康；
- 概念提示错误作物；
- 模态标签被打乱；
- 文本声称存在 NIR，但实际只有 RGB；
- 提示要求长势评估，但输入仅局部病斑图。

用于评估模型是否盲目服从错误语义条件。

---

# 14. 评价指标

## 14.1 分类任务

- Accuracy；
- Macro-F1；
- Weighted-F1；
- Balanced Accuracy；
- Per-class Recall；
- ECE 校准误差。

## 14.2 图像描述

- BLEU-4；
- METEOR；
- ROUGE-L；
- CIDEr；
- SPICE；
- 农业实体 Precision/Recall/F1；
- 症状实体 F1；
- 可选专家人工评分。

仅使用 BLEU 不足以评价农业描述质量。

## 14.3 病虫害问答

- Exact Match；
- Choice Accuracy；
- Macro-F1；
- Disease Entity F1；
- Symptom Entity F1；
- Explanation Faithfulness；
- Hallucination Rate。

## 14.4 长势任务

若为分类：

- Accuracy；
- Macro-F1；
- Cohen’s Kappa。

若为回归：

- MAE；
- RMSE；
- \(R^2\)；
- Spearman 相关系数。

## 14.5 光谱重建

- SAM；
- RMSE；
- ERGAS；
- PSNR；
- SSIM；
- 波段级误差曲线。

## 14.6 MoE 路由指标

- Expert Utilization；
- Load CV；
- Router Entropy；
- Task–Expert Mutual Information；
- Modality–Expert Mutual Information；
- Expert Drop Performance；
- Routing Stability；
- Token Overflow Rate。

## 14.7 效率指标

- 总参数量；
- 激活参数量；
- FLOPs；
- 训练显存；
- 推理显存；
- 单样本延迟；
- batch throughput；
- 每个任务的平均 token 成本。

---

# 15. 统计检验与结果报告

## 15.1 随机种子

主要实验建议至少 3 个随机种子：

```text
seed = 42, 123, 2026
```

报告均值和标准差。

## 15.2 置信区间

对于主要任务指标，建议报告 bootstrap 95% CI。

## 15.3 显著性检验

- 分类：McNemar test；
- 连续指标：paired t-test 或 Wilcoxon signed-rank test；
- 多数据集平均：按数据集配对比较；
- 多次比较需要进行校正。

## 15.4 公平性要求

所有核心对比必须固定：

- 数据；
- 划分；
- backbone；
- LLM；
- 训练预算；
- 最大输入分辨率；
- 最大文本长度；
- 评测脚本。

MoE 需要同时给出：

- 总参数量匹配对比；
- 激活参数量匹配对比。

---

# 16. 可解释性实验

## 16.1 Query 可视化

对以下任务分别展示：

- 分类；
- 病害诊断；
- 长势评估；
- 空间关系；
- 图像描述。

可视化内容：

- RGB 区域注意力；
- HSI 波段注意力；
- MSI 模态权重；
- Query 对不同模态 token 的交叉注意力。

## 16.2 Router 可视化

绘制：

- Task × Expert 热力图；
- Modality × Expert 热力图；
- Concept × Expert 热力图；
- Layer × Expert 利用率；
- 单个样本的 token 路由轨迹。

## 16.3 专家功能验证

通过以下干预判断专家功能：

- 屏蔽 Spectral Expert；
- 屏蔽 Spatial Expert；
- 屏蔽 Reasoning Expert；
- 交换两个专家参数；
- 将 Router 输出随机化。

若屏蔽 Spectral Expert 主要影响 HSI 分类和长势，而对普通 RGB 描述影响较小，才能支持“光谱专家”这一解释。

---

# 17. 推荐的论文主表与主图

## Figure 1：整体模型图

展示三个 Contribution 和完整训练流程。

## Figure 2：光谱保持预训练示意与结果

包括：

- 掩码重建；
- 光谱曲线恢复；
- SAM 对比；
- 跨模态检索。

## Figure 3：动态 Query 可视化

展示不同任务对应的：

- 模态选择；
- 区域选择；
- 波段选择。

## Figure 4：MoE 路由与专家分化

展示：

- Task × Expert 热力图；
- Modality × Expert 热力图；
- Layer-wise utilization。

## Figure 5：定性案例

至少包含：

- 正确分类；
- 病害诊断；
- 长势判断；
- 空间关系；
- 缺失模态；
- 失败案例。

---

## Table 1：数据集统计

列出样本、模态、任务、标注和划分。

## Table 2：与主流基线的总体比较

分别报告分类、描述、长势、病害和平均结果。

## Table 3：总体贡献消融

A0—Full。

## Table 4：Contribution 1 消融

重建、SAM、对比学习组合。

## Table 5：Contribution 2 消融

Task、Concept、Text 和 Query 数量。

## Table 6：Contribution 3 消融

Router 条件、专家数量、Top-k 和 Shared Expert。

## Table 7：鲁棒性实验

缺失模态、噪声、错位和跨域。

## Table 8：参数量与效率

Dense、Standard MoE 和 AgriMoE。

---

# 18. 最小可行版本与完整版本

## 18.1 最小可行版本（建议先完成）

### 数据

- WHU-Hi；
- 一个真实配准 RGB—MSI 数据集；
- CDDM；
- PlantExpertVQA；
- AgroMind 作为评测。

### 模型

- 一个视觉 backbone；
- 32 个动态 Query；
- 5 个专家；
- Shared + Top-2；
- LLM 使用 LoRA。

### 必做实验

1. Contribution 1 完整消融；
2. Fixed Query vs Dynamic Query；
3. Dense vs Standard MoE vs Semantic MoE；
4. 缺失模态鲁棒性；
5. Task × Expert 热力图；
6. 参数与延迟对比。

该版本已足以形成一篇完整论文主线。

---

## 18.2 完整扩展版本

在最小版本基础上加入：

- SICKLE 长势与物候；
- 多阶段水稻数据；
- EarthVQA 空间推理；
- AgMMU 农业知识评测；
- 多时相建模；
- 传感器不确定性；
- 偏好对齐；
- 跨地点和跨传感器泛化。

---

# 19. 推荐实验执行顺序

## Phase A：确认 Contribution 1 是否成立

1. 只做 WHU-Hi；
2. 完成 HSI 掩码重建；
3. 加 SAM；
4. 加 HSI-derived RGB/MSI 对比；
5. 加真实 RGB—MSI 数据验证；
6. 做线性分类探针。

**停止条件**：如果 SAM 和对比学习不能提高下游任务或光谱指标，需要先修正预训练目标，不应继续堆叠 Query 和 MoE。

---

## Phase B：确认 Contribution 2 是否成立

1. 使用 CDDM 和 PlantExpertVQA；
2. 固定视觉编码器；
3. 比较固定 Query、文本 Query、任务 Query、概念 Query；
4. 可视化区域和波段注意力；
5. 检查 Query 是否真正随任务变化。

**停止条件**：如果不同任务的 Query 响应几乎相同，应加强任务/概念监督或减少通用 Query 的主导作用。

---

## Phase C：确认 Contribution 3 是否成立

1. 先做 Dense 多任务模型；
2. 替换为 Standard MoE；
3. 加 Task 条件；
4. 加 Concept 条件；
5. 加 Modality 条件；
6. 检查专家塌缩；
7. 进行专家屏蔽实验。

**停止条件**：如果 Semantic MoE 只增加参数但不优于 Dense 或 Standard MoE，不应仅凭路由热力图宣称专家专业化。

---

## Phase D：完整联合训练

1. 加入长势和空间推理任务；
2. 进行多任务均衡采样；
3. 统一训练；
4. 执行全部主实验；
5. 锁定模型和评测脚本；
6. 最后再进行超参数精调。

---

# 20. 推荐项目目录

```text
AgriMoE/
├── configs/
│   ├── stage1_pretrain.yaml
│   ├── stage2_queryformer.yaml
│   ├── stage3_moe.yaml
│   └── stage4_multitask.yaml
├── data/
│   ├── converters/
│   ├── manifests/
│   ├── splits/
│   └── dataset_cards/
├── models/
│   ├── modality_embeddings.py
│   ├── spectral_encoder.py
│   ├── semantic_guidance.py
│   ├── query_former.py
│   ├── semantic_router.py
│   ├── experts.py
│   └── agrimoe.py
├── losses/
│   ├── reconstruction.py
│   ├── spectral_angle.py
│   ├── contrastive.py
│   ├── router_balance.py
│   └── multitask.py
├── train/
│   ├── train_stage1.py
│   ├── train_stage2.py
│   ├── train_stage3.py
│   └── train_stage4.py
├── evaluation/
│   ├── eval_classification.py
│   ├── eval_caption.py
│   ├── eval_vqa.py
│   ├── eval_growth.py
│   ├── eval_spectral.py
│   └── eval_routing.py
├── visualization/
│   ├── query_attention.py
│   ├── spectral_attention.py
│   └── routing_heatmap.py
└── scripts/
    ├── run_ablation_c1.sh
    ├── run_ablation_c2.sh
    ├── run_ablation_c3.sh
    └── run_robustness.sh
```

---

# 21. 推荐配置示例

```yaml
model:
  visual_backbone: vit_base_patch16
  query_former:
    num_layers: 6
    hidden_dim: 768
    num_queries: 32
    learnable_queries: 16
    task_queries: 4
    concept_queries: 8
    text_queries: 4
  moe:
    enabled: true
    num_experts: 5
    top_k: 2
    shared_expert: true
    capacity_factor: 1.25
    moe_layer_ratio: 0.33
    router_conditions:
      - token
      - task
      - concept
      - modality
  llm:
    train_mode: lora
    lora_rank: 32
    lora_alpha: 32
    lora_dropout: 0.05

training:
  precision: bf16
  gradient_checkpointing: true
  gradient_clip: 1.0
  seeds: [42, 123, 2026]

loss:
  reconstruction: 1.0
  spectral_angle: 0.2
  cross_modal_contrastive: 0.1
  concept_prediction: 0.2
  task_prediction: 0.1
  router_balance: 0.01
  router_z_loss: 0.001
```

---

# 22. 关键风险与解决方案

## 风险 1：模型忽略 HSI/MSI，仅依赖 RGB

### 表现

- 删除 HSI/MSI 后性能变化很小；
- Router 很少选择 Spectral Expert；
- Query 对光谱 token 注意力接近零。

### 解决

- 模态均衡采样；
- RGB modality dropout；
- 增加光谱相关任务；
- 强化 HSI/MSI 自监督；
- 设置跨模态检索和缺失模态训练。

---

## 风险 2：语义模块被模型忽略

### 表现

- 删除 Task/Concept 后几乎无影响；
- Query 在不同任务下高度相似。

### 解决

- 增加 task/concept 辅助预测；
- 训练时随机删除通用 Query；
- 对错误语义条件构造负样本；
- 对 Query 注意力增加弱监督。

---

## 风险 3：专家塌缩

### 表现

- 大多数 token 只进入 1 个专家；
- 部分专家长期无样本；
- Router entropy 极低。

### 解决

- Dense 权重复制初始化；
- Router warmup；
- Load balance；
- 降低 Router 学习率；
- 增加 capacity factor；
- 训练早期使用 router noise。

---

## 风险 4：专家没有真实专业化

### 表现

- 各任务专家分布相同；
- 删除任意专家影响相似；
- 专家输出高度相似。

### 解决

- 增加任务、概念和模态条件；
- 加入具有明确差异的光谱、空间和推理任务；
- 检查多任务采样是否过度单一；
- 谨慎加入低权重专家去相关损失。

---

## 风险 5：不同尺度数据直接混合导致冲突

### 表现

- 叶片病害和遥感场景互相干扰；
- Query 无法定位尺度；
- 描述出现近景/遥感语义混乱。

### 解决

- 加 Scale Embedding；
- 加场景类型标签；
- 分阶段训练；
- 在 batch 中控制尺度比例；
- 设置近景和遥感的共享/专属专家分析。

---

# 23. 论文结论需要满足的证据链

最终不能只证明完整模型分数更高，还需要形成以下证据链：

## 对 Contribution 1

1. SAM 更低；
2. 重建质量更高；
3. 跨模态检索更好；
4. 下游分类和长势更好；
5. 真实配准 RGB—MSI 上仍有效。

## 对 Contribution 2

1. 动态 Query 优于固定 Query；
2. 不同任务选择不同模态/区域/波段；
3. 删除任务语义或概念语义后性能下降；
4. 注意力与农业证据具有一致性。

## 对 Contribution 3

1. Semantic MoE 优于 Dense 和 Standard MoE；
2. 在相近激活参数量下仍有优势；
3. 专家利用率不塌缩；
4. 任务和模态与专家分配存在稳定关联；
5. 屏蔽对应专家会主要影响相应任务。

只有三条证据链都成立，才能稳妥地将三部分写成独立核心创新。

---

# 24. 最终推荐

实际执行时，优先保证主线可验证，不要一开始加入过多扩展模块。推荐顺序为：

1. **先完成光谱保持预训练，并证明其对 HSI/MSI 下游任务有明确收益；**
2. **再加入农业语义 Query-Former，证明 Query 会随任务、概念和模态变化；**
3. **最后加入语义条件化 MoE，并通过 Dense、Standard MoE 和 Semantic MoE 的严格对比证明价值；**
4. **多任务统一输出作为整体应用框架，不单独包装成第四个主要创新；**
5. **鲁棒性、缺失模态和跨域实验用于增强论文完整性与可信度。**

该方案的核心逻辑为：

```text
保持可靠的光谱信息
        ↓
利用农业语义选择有效证据
        ↓
将证据分配给专业化能力专家
        ↓
完成分类、描述、长势和病虫害多任务预测
```

