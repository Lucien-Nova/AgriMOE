# AgriMoE Stage 1 模型架构图

> 本文档描述当前正式冻结的 Stage 1 模型，而不是早期方案中的泛化设计。图中的模块、维度和训练目标均对应当前实现。

## 1. 一句话概括

Stage 1 使用**一个共享的波长条件 DOFA 视觉编码器**处理 RGB、MSI 和 HSI，通过空间掩码与光谱掩码构造输入；编码结果进入**共享 Transformer 重建解码器**，再由 RGB/MSI/HSI 三个模态专用输出头恢复原始像素，并联合优化掩码重建、HSI 光谱角和 RGB–MSI 跨模态对比目标。

## 2. 正式模型总架构图

```mermaid
flowchart LR
    subgraph INPUT[多模态输入]
        RGB[RGB
        3 channels
        224x224 target]
        MSI[MSI
        12 Sentinel-2 bands
        120x120 -> 224x224]
        HSI[HSI
        270 bands
        16x16 -> 224x224]
    end

    subgraph META[物理元数据]
        WL[中心波长向量]
        PM[Band padding mask]
    end

    subgraph MASK[模态对应的掩码输入]
        RM[RGB: spatial patch mask]
        MM[MSI: spatial mask + random band mask]
        HM[HSI: spatial mask + spectral span mask]
    end

    RGB --> RM
    MSI --> MM
    HSI --> HM
    WL --> ENCODER
    PM --> ENCODER
    RM --> ENCODER
    MM --> ENCODER
    HM --> ENCODER

    subgraph ENCODER[共享波长条件 DOFA 视觉编码器]
        PATCH[Dynamic patch embedding
        wavelength-conditioned]
        DOFA[DOFA ViT backbone
        spatial tokens: 196 x 768
        pooled feature: 768]
        BAND[WavelengthAwareBandTokenizer
        MSI/HSI band tokens: C x 256]
        PATCH --> DOFA
        DOFA --> TOKENS[Spatial tokens]
        DOFA --> POOLED[Pooled representation]
        BAND
    end

    RM --> PATCH
    MM --> PATCH
    HM --> PATCH
    MM --> BAND
    HM --> BAND

    TOKENS --> DECODER
    BAND --> DECODER

    subgraph DECODER[共享 Transformer 重建解码器]
        SP[Spatial projection
        768 -> 256]
        BP[Band projection
        256 -> 256]
        POS[Position projection
        2 -> 256 -> 256]
        EMB[Modality embedding + token-type embedding]
        TR[Transformer encoder
        2 layers, 8 heads
        decoder dimension 256]
        SP --> TR
        BP --> TR
        POS --> TR
        EMB --> TR
    end

    TR --> RH_RGB[RGB output head
    256 -> 3 x 16 x 16]
    TR --> RH_MSI[MSI output head
    256 -> 12 x 16 x 16]
    TR --> RH_HSI[HSI output head
    256 -> 270 x 16 x 16]

    RH_RGB --> RGB_OUT[RGB reconstruction]
    RH_MSI --> MSI_OUT[MSI reconstruction]
    RH_HSI --> HSI_OUT[HSI reconstruction]
```

### 图中应保留的核心信息

1. RGB、MSI、HSI 不是简单拼接成一个输入，而是通过同一个 DOFA 编码器、不同的波长元数据和模态掩码进入共享表征空间。
2. MSI 与 HSI 额外经过 `WavelengthAwareBandTokenizer`，生成光谱 Band Token；RGB 不使用 Band Token。
3. 三种模态共用 Transformer 解码骨干，但使用三个模态专用输出头。
4. 输出头恢复的是 `16x16` patch 网格拼接后的 `224x224` 图像。

## 3. 输入与掩码模块

```mermaid
flowchart TB
    subgraph R[RGB 分支]
        R0[RGB target
        3 x H x W]
        R1[50% spatial patch mask
        patch size 16 x 16]
        R2[masked RGB
        3 x 224 x 224]
        R0 --> R1 --> R2
    end

    subgraph M[MSI 分支]
        M0[MSI target
        12 x H x W]
        M1[50% spatial patch mask]
        M2[20% random band mask]
        M3[masked MSI]
        M0 --> M1 --> M3
        M0 --> M2 --> M3
    end

    subgraph H[HSI 分支]
        H0[HSI target
        270 x H x W]
        H1[50% spatial patch mask]
        H2[15% spectral span mask
        span length 12]
        H3[masked HSI]
        H0 --> H1 --> H3
        H0 --> H2 --> H3
    end

    R2 --> D[DOFA wavelength-conditioned encoder]
    M3 --> D
    H3 --> D
    W[Wavelength vector
    RGB: 665/560/490 nm
    MSI/HSI: manifest metadata] --> D
    P[Padding mask
    padded bands excluded] --> D
```

掩码只用于构造输入和确定重建监督区域。对 MSI/HSI，padding channel 是元数据占位，不是预测目标；HSI 的光谱角损失在有效的被监督像素上计算。

## 4. DOFA 与 Band Token 编码模块

```mermaid
flowchart LR
    X[masked modality image]
    W[wavelengths]
    P[band padding mask]

    X --> D[DOFA dynamic patch embedding]
    W --> D
    P --> D
    D --> V[DOFA ViT blocks]
    V --> S[spatial tokens
    B x 196 x 768]
    V --> G[global pooled feature
    B x 768]

    X --> BT[WavelengthAwareBandTokenizer]
    W --> BT
    P --> BT
    BT --> B[band tokens
    B x C x 256]
    BT --> BW[band validity / wavelength metadata]

    S --> A[alignment projector
    LayerNorm(768) + Linear(768,256)]
    G --> A
    A --> Z[modality representation
    used by RGB-MSI contrastive loss]
```

### 4.1 实际维度

| 模块 | 当前实现 |
|---|---|
| DOFA 输入空间 | `224 x 224` |
| DOFA patch 网格 | `14 x 14 = 196` 个空间 token |
| DOFA 空间特征 | `768` |
| Band Token 维度 | `256` |
| Alignment Projector | `LayerNorm(768) -> Linear(768, 256)` |
| RGB 波长 | `0.665, 0.560, 0.490 μm` |
| BigEarthNet MSI 波段数 | `12` |
| WHU-Hi HSI 波段数 | `270` |

## 5. 共享重建解码器模块图

```mermaid
flowchart TB
    ST[Spatial tokens
    B x 196 x 768] --> SP[Spatial projection
    Linear 768 -> 256]
    ST --> PE[2-D normalized spatial coordinates]
    PE --> PP[Position projection
    Linear 2 -> 256 -> 256]

    BT[MSI/HSI band tokens
    B x C x 256] --> BP[Band projection
    Linear 256 -> 256]

    SP --> ADD[Add spatial position,
    modality embedding,
    token-type embedding]
    PP --> ADD
    BP --> ADD_B[Add modality embedding
    and band token-type embedding]
    ADD --> CAT[Concatenate spatial tokens
    and optional band tokens]
    ADD_B --> CAT
    CAT --> T[TransformerEncoder
    d_model=256, heads=8, layers=2]

    T --> SOUT[First 196 outputs
    spatial decoded tokens]
    SOUT --> RGBH[RGB head
    3 x 16 x 16 per token]
    SOUT --> MSIH[MSI head
    12 x 16 x 16 per token]
    SOUT --> HSIH[HSI head
    270 x 16 x 16 per token]
```

解码器的共享部分负责建立空间和光谱上下文；最终输出头通过模态条件选择不同的通道数。Band Token 仅提供光谱上下文，不改变空间重建网格，因此输出始终来自前 `196` 个空间位置。

## 6. Stage 1 训练目标

```mermaid
flowchart LR
    R[RGB reconstruction] --> LREC[Masked reconstruction loss]
    M[MSI reconstruction] --> LREC
    H[HSI reconstruction] --> LREC
    H --> LSAM[Spectral Angle loss
    HSI only]
    ZR[RGB clean pooled feature] --> LC[Cross-modal InfoNCE]
    ZM[MSI clean pooled feature] --> LC
    LREC --> TOTAL[Stage 1 total loss]
    LSAM --> TOTAL
    LC --> TOTAL
```

当前正式权重为：

\[
\mathcal{L}_{Stage1} =
1.0(\mathcal{L}_{RGB-rec}+\mathcal{L}_{MSI-rec}+\mathcal{L}_{HSI-rec})
+0.2\mathcal{L}_{SAM}+0.1\mathcal{L}_{contrastive}.
\]

其中重建损失是仅作用于显式 mask 区域的 MSE；HSI 额外使用光谱角损失；跨模态对比项使用同一 BigEarthNet patch 派生的 RGB–MSI 配对。当前正式冻结的最佳 Development 指标为：

| 指标 | 数值 |
|---|---:|
| RGB reconstruction loss | `0.0005053135` |
| MSI reconstruction loss | `0.0005526440` |
| HSI reconstruction loss | `0.0002209034` |
| Spectral angle loss | `0.03199093` |
| Cross-modal contrastive loss | `0.00709945` |
| Total loss | `0.00838699` |

## 7. 数据配对关系：画图时必须标注

当前正式 Stage 1 并不存在一个同时包含配准 RGB、MSI、HSI 的单一三模态场景：

- **RGB + MSI**：来自同一个 BigEarthNet-S2 patch；RGB 是由 Sentinel-2 的 `B04/B03/B02` 派生的真实配对视图。
- **HSI**：来自独立的 WHU-Hi LongKou 空间 patch，包含 270 个波段和对应波长元数据。
- 因此论文图中可以并列展示三种模态的输入/掩码/重建流程，但不能把 BigEarthNet 的 RGB/MSI 和 WHU-Hi 的 HSI 标注为“同一场景三模态配准图”。

推荐图注：

> **Stage 1 spectral-preserving pretraining architecture.** RGB and MSI are paired views derived from the same BigEarthNet-S2 patch, while HSI samples are independently drawn from WHU-Hi LongKou. A shared wavelength-conditioned DOFA encoder produces spatial tokens, and MSI/HSI additionally provide wavelength-aware band tokens. A shared Transformer reconstruction decoder with modality-specific heads reconstructs RGB, MSI, and HSI under spatial–spectral masking.

## 8. PPT/论文绘图时的版式建议

### 主架构图（推荐横向）

```text
[RGB / MSI / HSI inputs]
          |
[spatial-spectral masking + wavelengths]
          |
[shared DOFA encoder]
      /             \
[spatial tokens] [band tokens]
      \             /
 [shared Transformer decoder]
      /       |       \
 [RGB head] [MSI head] [HSI head]
      |       |       |
 [RGB rec] [MSI rec] [HSI rec]
```

### 右下角放创新点

用三个强调框标注：

1. **Wavelength-conditioned shared encoder**：不同传感器波段通过物理波长条件化到统一视觉空间。
2. **Joint spatial–spectral masking**：HSI/MSI 同时进行空间和光谱维度的掩码重建。
3. **Shared decoder + modality-specific heads**：共享跨模态解码器，同时保留不同模态的输出通道结构。

### 不建议放入 Stage 1 主图的模块

以下属于 Stage 2/Stage 3，不应混入 Stage 1 重建架构图：

- Query-Former / Dynamic Query；
- Agricultural Concept Bank；
- Semantic Router；
- Top-2 MoE Specialists；
- Qwen2.5 language decoder。

如果要画完整 AgriMoE 总模型，应把本图作为左侧 **Stage 1 visual foundation**，再连接到 Stage 2 的视觉摘要适配器和 Stage 3 的语义条件 MoE，而不是在 Stage 1 图中展开这些后续模块。

## 9. 代码对应关系

| 架构模块 | 代码位置 |
|---|---|
| Stage 1 主模型 | `agrimoe/models/pretraining/dofa_stage1.py:DOFAUnifiedStage1Model` |
| DOFA 适配器 | `agrimoe/models/backbones/dofa_adapter.py:DOFABackboneAdapter` |
| 波长 Band Token | `agrimoe/models/encoders/modality_encoders.py:WavelengthAwareBandTokenizer` |
| 共享重建解码器 | `agrimoe/models/pretraining/decoders.py:SharedTransformerReconstructionDecoder` |
| Stage 1 损失 | `agrimoe/losses/stage1.py` |
| RGB/MSI 数据 | `agrimoe/data/bigearthnet.py:BigEarthNetMSIPatchDataset` |
| HSI 数据 | `agrimoe/data/envi.py:WHUHiPatchDataset` |
| 正式 Stage 1 配置 | `configs/stage1_formal_phase_a.json`、`configs/stage1_formal_phase_b.json` |
| 冻结 checkpoint | `outputs/stage1_formal_v1/seed_20260727/phase_b/checkpoint_best.pt` |
