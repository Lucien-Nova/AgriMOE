# AgriMoE 固定权重论文评测结果

25:75 CDDM/Plant LoRA，单 checkpoint（seed 20261052）。完整历史 retained Test，共 188,743 条；分数为百分数，差值为百分点。以下结果不代填严格等预算 Track B 三种子主表。

## 五数据集 Test

| 数据集 | N | 对应主指标 | 主指标 (%) | Micro Token F1 | Macro-task Token F1 | Micro Task Correct | Macro-task Task Correct |
|---|---:|---|---:|---:|---:|---:|---:|
| CDDM | 1,168 | macro-task token_f1 | 82.51 | 82.51 | 82.51 | 50.34 | 50.34 |
| PlantExpertVQA | 108,865 | macro-task token_f1 | 66.81 | 57.35 | 66.81 | 12.56 | 25.30 |
| EarthVQA | 55,893 | macro-task task_correct | 28.17 | 44.64 | 29.53 | 42.76 | 28.17 |
| AgMMU | 768 | micro task_correct | 43.36 | 0.60 | 0.66 | 43.36 | 42.31 |
| AgroMind | 22,049 | macro-task task_correct | 20.35 | 22.74 | 21.89 | 23.29 | 20.35 |

主指标遵循外部配对表的聚合口径。纯诊断子任务、short 严格 EM 和其他模式/任务分数见标量 JSON。

| 数据集 | BLEU-4 (0–100) | METEOR | CIDEr-D | BERTScore F1 |
|---|---:|---:|---:|---:|
| CDDM | 62.5412 | 0.7967 | 6.2966 | 0.9083 |
| PlantExpertVQA | 39.5514 | 0.5088 | 1.9165 | 0.7997 |

| 框定位 | N | mIoU (%) | Acc@0.5 (%) |
|---|---:|---:|---:|
| AgroMind | 620 | 0.00 | 0.00 |

## Development 干预

每个条件 2,283 条。Primary：生成用 Token F1，结构化或短答案用 Task Correct；Δ 为干预减正确视觉基线。 原始 JSON 的 `dev_cluster_statistics` 使用反方向（正确视觉基线减干预）；置信区间也按这一方向报告。Holm 校正 p 值为双侧，换方向不改变它。

| 条件 | Primary 宏分 (%) | Δ | CDDM micro (%) | PlantExpertVQA micro (%) | Holm p |
|---|---:|---:|---:|---:|---:|
| correct | 64.36 | +0.00 | 70.15 | 58.24 | — |
| dense_only | 54.95 | -9.41 | 56.09 | 53.43 | 0.0028 |
| feature_mask | 64.32 | -0.04 | 70.19 | 58.13 | 1 |
| feature_noise | 64.41 | +0.05 | 70.37 | 58.13 | 1 |
| fixed_pair | 59.32 | -5.04 | 63.26 | 55.04 | 0.0028 |
| mask0 | 64.43 | +0.07 | 70.25 | 58.28 | 1 |
| mask1 | 64.50 | +0.14 | 70.13 | 58.54 | 1 |
| mask2 | 63.95 | -0.42 | 70.12 | 57.44 | 0.7607 |
| mask3 | 61.70 | -2.66 | 66.99 | 56.09 | 0.0028 |
| no_prefix | 42.92 | -21.44 | 61.10 | 24.56 | 0.0028 |
| no_residual | 44.35 | -20.02 | 58.49 | 30.02 | 0.0028 |
| random_router | 62.59 | -1.77 | 67.97 | 56.87 | 0.0028 |
| swap01 | 64.26 | -0.10 | 70.15 | 58.04 | 1 |
| wrong_visual | 53.81 | -10.56 | 66.73 | 40.64 | 0.0028 |
| zero_visual | 44.73 | -19.64 | 59.06 | 30.19 | 0.0028 |

## 外部模型配对比较

Δ 为本模型减外部运行；10,000 次按任务内图像聚类 bootstrap，Holm 校正覆盖本表。外部历史分数不变；各训练轨道分开解读。

| 轨道 | 外部模型 | Seed | 数据集 | Δ | 95% CI | Holm p |
|---|---|---:|---|---:|---|---:|
| B | LLaVA-1.5-7B | 20260911 | CDDM | -3.43 | [-4.61, -2.27] | 0.017 |
| B | LLaVA-1.5-7B | 20260911 | PlantExpertVQA | +5.15 | [+4.80, +5.50] | 0.017 |
| B | LLaVA-1.5-7B | 20260911 | EarthVQA | -2.23 | [-3.56, -0.89] | 0.018 |
| B | LLaVA-1.5-7B | 20260911 | AgMMU | -7.68 | [-11.85, -3.52] | 0.0216 |
| B | LLaVA-1.5-7B | 20260911 | AgroMind | -7.80 | [-8.68, -6.93] | 0.017 |
| B | LLaVA-1.5-7B | 20260912 | CDDM | -3.11 | [-4.33, -1.90] | 0.017 |
| B | LLaVA-1.5-7B | 20260912 | PlantExpertVQA | +5.20 | [+4.85, +5.56] | 0.017 |
| B | LLaVA-1.5-7B | 20260912 | EarthVQA | -2.21 | [-3.54, -0.86] | 0.0288 |
| B | LLaVA-1.5-7B | 20260912 | AgMMU | -7.03 | [-11.33, -2.73] | 0.0414 |
| B | LLaVA-1.5-7B | 20260912 | AgroMind | -8.34 | [-9.19, -7.49] | 0.017 |
| B | LLaVA-1.5-7B | 20260913 | CDDM | -3.26 | [-4.46, -2.05] | 0.017 |
| B | LLaVA-1.5-7B | 20260913 | PlantExpertVQA | +4.40 | [+4.08, +4.71] | 0.017 |
| B | LLaVA-1.5-7B | 20260913 | EarthVQA | -1.62 | [-2.96, -0.29] | 0.2106 |
| B | LLaVA-1.5-7B | 20260913 | AgMMU | -7.81 | [-11.98, -3.52] | 0.018 |
| B | LLaVA-1.5-7B | 20260913 | AgroMind | -8.07 | [-8.93, -7.21] | 0.017 |
| B | Qwen2.5-VL-3B-Instruct | 20260911 | CDDM | +2.23 | [+0.94, +3.46] | 0.0216 |
| B | Qwen2.5-VL-3B-Instruct | 20260911 | PlantExpertVQA | +21.04 | [+20.64, +21.44] | 0.017 |
| B | Qwen2.5-VL-3B-Instruct | 20260911 | EarthVQA | -1.69 | [-2.82, -0.59] | 0.06299 |
| B | Qwen2.5-VL-3B-Instruct | 20260911 | AgMMU | -21.88 | [-25.78, -17.97] | 0.017 |
| B | Qwen2.5-VL-3B-Instruct | 20260911 | AgroMind | -8.87 | [-9.73, -7.99] | 0.017 |
| B | Qwen2.5-VL-3B-Instruct | 20260912 | CDDM | +1.74 | [+0.49, +2.98] | 0.1122 |
| B | Qwen2.5-VL-3B-Instruct | 20260912 | PlantExpertVQA | +21.62 | [+21.21, +22.04] | 0.017 |
| B | Qwen2.5-VL-3B-Instruct | 20260912 | EarthVQA | -1.73 | [-2.89, -0.62] | 0.06299 |
| B | Qwen2.5-VL-3B-Instruct | 20260912 | AgMMU | -22.40 | [-26.43, -18.49] | 0.017 |
| B | Qwen2.5-VL-3B-Instruct | 20260912 | AgroMind | -9.84 | [-10.73, -8.96] | 0.017 |
| B | Qwen2.5-VL-3B-Instruct | 20260913 | CDDM | +1.82 | [+0.47, +3.15] | 0.1376 |
| B | Qwen2.5-VL-3B-Instruct | 20260913 | PlantExpertVQA | +21.46 | [+21.06, +21.87] | 0.017 |
| B | Qwen2.5-VL-3B-Instruct | 20260913 | EarthVQA | -2.29 | [-3.47, -1.13] | 0.018 |
| B | Qwen2.5-VL-3B-Instruct | 20260913 | AgMMU | -21.88 | [-25.91, -17.97] | 0.017 |
| B | Qwen2.5-VL-3B-Instruct | 20260913 | AgroMind | -10.20 | [-11.07, -9.31] | 0.017 |
| B-ext | GeoChat-7B | 20260891 | CDDM | -3.47 | [-4.68, -2.26] | 0.017 |
| B-ext | GeoChat-7B | 20260891 | PlantExpertVQA | +9.77 | [+9.45, +10.09] | 0.017 |
| B-ext | GeoChat-7B | 20260891 | EarthVQA | +0.69 | [-0.61, +1.97] | 1 |
| B-ext | GeoChat-7B | 20260891 | AgMMU | +1.30 | [-2.99, +5.60] | 1 |
| B-ext | GeoChat-7B | 20260891 | AgroMind | -9.08 | [-9.94, -8.20] | 0.017 |
| B-ext | SkySenseGPT-7B | 20260891 | CDDM | -3.34 | [-4.52, -2.18] | 0.017 |
| B-ext | SkySenseGPT-7B | 20260891 | PlantExpertVQA | +9.19 | [+8.91, +9.48] | 0.017 |
| B-ext | SkySenseGPT-7B | 20260891 | EarthVQA | -7.73 | [-8.90, -6.54] | 0.017 |
| B-ext | SkySenseGPT-7B | 20260891 | AgMMU | -1.56 | [-5.73, +2.73] | 1 |
| B-ext | SkySenseGPT-7B | 20260891 | AgroMind | -7.98 | [-8.87, -7.08] | 0.017 |
| C | Agri-LLaVA (reproduction) | 20260911 | CDDM | -0.37 | [-1.45, +0.70] | 1 |
| C | Agri-LLaVA (reproduction) | 20260911 | PlantExpertVQA | +9.30 | [+9.05, +9.55] | 0.017 |
| C | Agri-LLaVA (reproduction) | 20260911 | EarthVQA | -6.03 | [-7.06, -4.96] | 0.017 |
| C | Agri-LLaVA (reproduction) | 20260911 | AgMMU | +16.93 | [+12.50, +21.22] | 0.017 |
| C | Agri-LLaVA (reproduction) | 20260911 | AgroMind | -1.18 | [-2.01, -0.34] | 0.1008 |
| C | Agri-LLaVA (reproduction) | 20260912 | CDDM | -0.40 | [-1.48, +0.65] | 1 |
| C | Agri-LLaVA (reproduction) | 20260912 | PlantExpertVQA | +9.08 | [+8.84, +9.33] | 0.017 |
| C | Agri-LLaVA (reproduction) | 20260912 | EarthVQA | -4.34 | [-5.39, -3.27] | 0.017 |
| C | Agri-LLaVA (reproduction) | 20260912 | AgMMU | +17.19 | [+12.76, +21.49] | 0.017 |
| C | Agri-LLaVA (reproduction) | 20260912 | AgroMind | -1.03 | [-1.85, -0.20] | 0.2044 |
| C | Agri-LLaVA (reproduction) | 20260913 | CDDM | -1.51 | [-2.64, -0.38] | 0.147 |
| C | Agri-LLaVA (reproduction) | 20260913 | PlantExpertVQA | +8.71 | [+8.48, +8.96] | 0.017 |
| C | Agri-LLaVA (reproduction) | 20260913 | EarthVQA | -5.97 | [-6.96, -4.96] | 0.017 |
| C | Agri-LLaVA (reproduction) | 20260913 | AgMMU | +17.32 | [+12.89, +21.61] | 0.017 |
| C | Agri-LLaVA (reproduction) | 20260913 | AgroMind | +0.44 | [-0.37, +1.25] | 1 |
| C | AgriChat-7B | 20260891 | CDDM | -5.54 | [-6.75, -4.36] | 0.017 |
| C | AgriChat-7B | 20260891 | PlantExpertVQA | +15.27 | [+14.92, +15.63] | 0.017 |
| C | AgriChat-7B | 20260891 | EarthVQA | +0.46 | [-0.61, +1.51] | 1 |
| C | AgriChat-7B | 20260891 | AgMMU | -12.11 | [-16.54, -7.68] | 0.017 |
| C | AgriChat-7B | 20260891 | AgroMind | -14.37 | [-15.26, -13.46] | 0.017 |
| C | RS-LLaVA (reproduction) | 20260911 | CDDM | -0.20 | [-1.43, +1.01] | 1 |
| C | RS-LLaVA (reproduction) | 20260911 | PlantExpertVQA | +5.47 | [+5.09, +5.85] | 0.017 |
| C | RS-LLaVA (reproduction) | 20260911 | EarthVQA | +1.50 | [+0.53, +2.46] | 0.06299 |
| C | RS-LLaVA (reproduction) | 20260911 | AgMMU | -8.72 | [-13.02, -4.43] | 0.017 |
| C | RS-LLaVA (reproduction) | 20260911 | AgroMind | -4.60 | [-5.42, -3.78] | 0.017 |
| C | RS-LLaVA (reproduction) | 20260912 | CDDM | +0.15 | [-1.02, +1.28] | 1 |
| C | RS-LLaVA (reproduction) | 20260912 | PlantExpertVQA | +6.01 | [+5.60, +6.41] | 0.017 |
| C | RS-LLaVA (reproduction) | 20260912 | EarthVQA | +0.86 | [-0.14, +1.84] | 1 |
| C | RS-LLaVA (reproduction) | 20260912 | AgMMU | -8.85 | [-13.28, -4.55] | 0.017 |
| C | RS-LLaVA (reproduction) | 20260912 | AgroMind | -4.92 | [-5.75, -4.08] | 0.017 |
| C | RS-LLaVA (reproduction) | 20260913 | CDDM | -0.46 | [-1.66, +0.74] | 1 |
| C | RS-LLaVA (reproduction) | 20260913 | PlantExpertVQA | +5.88 | [+5.47, +6.30] | 0.017 |
| C | RS-LLaVA (reproduction) | 20260913 | EarthVQA | +1.77 | [+0.79, +2.72] | 0.0216 |
| C | RS-LLaVA (reproduction) | 20260913 | AgMMU | -6.90 | [-11.46, -2.47] | 0.0484 |
| C | RS-LLaVA (reproduction) | 20260913 | AgroMind | -4.63 | [-5.45, -3.81] | 0.017 |
| C | SkyEyeGPT | 20260891 | CDDM | +27.36 | [+25.94, +28.79] | 0.017 |
| C | SkyEyeGPT | 20260891 | PlantExpertVQA | +43.66 | [+43.39, +43.94] | 0.017 |
| C | SkyEyeGPT | 20260891 | EarthVQA | +15.45 | [+14.56, +16.33] | 0.017 |
| C | SkyEyeGPT | 20260891 | AgMMU | +14.32 | [+10.03, +18.62] | 0.017 |
| C | SkyEyeGPT | 20260891 | AgroMind | +4.82 | [+4.03, +5.60] | 0.017 |
| C/reproduction | RSGPT reproduction | 20260891 | CDDM | -10.42 | [-11.60, -9.23] | 0.017 |
| C/reproduction | RSGPT reproduction | 20260891 | PlantExpertVQA | +2.04 | [+1.84, +2.24] | 0.017 |
| C/reproduction | RSGPT reproduction | 20260891 | EarthVQA | -0.23 | [-1.20, +0.75] | 1 |
| C/reproduction | RSGPT reproduction | 20260891 | AgMMU | +10.81 | [+6.38, +15.23] | 0.017 |
| C/reproduction | RSGPT reproduction | 20260891 | AgroMind | -6.09 | [-6.97, -5.22] | 0.017 |

## 效率与审计

- NVIDIA A40，batch=1，128 条 × 3 次；8 次预热不计入，使用历史独占测量。
- `model.generate` 均值 / P50 / P95：4985.7 / 2830.9 / 12541.9 ms；prefill 244.8 ms，decode 5.06 token/s。
- 模型参数 3,095,706,633；峰值保留显存 6.07 GiB。FLOPs 仅统计受支持算子，见 JSON。
- 64/64 任务封存并通过 CPU 审计。有效生成 223,380 次（继承 167,062；v9 新生成 56,318）；0 更新、0 反向。累计 worker-wall 上界 290.12 小时。
- 控制器结束：2026-11-27T20:15:57.888864+08:00。联合封存 SHA256：`9f88929639716efd6b73dc617bbfc23e3c63a3ef760ae6829baaf4888a3d7cfc`。

本轮只补固定权重评测。独立确认、严格等预算三种子、重训架构消融及专家人工评价仍独立列为未完成。
