---
title: "GLM/智谱 AI 技术路线总览"
---

# GLM/智谱 AI 技术路线总览

> GLM (General Language Model) 是智谱 AI (Zhipu AI) 与清华大学 KEG 实验室开发的大语言模型系列。
> 最后更新：2026-12-31

---

## 页面列表(按层次)

> **段位与阅读顺序**(kb-reorg P7 Task 7,2026-07-31):段 0(01-09)入门/概要——`glm_5_analysis` 是 GLM-5 论文的概要总览,也是下方 7 篇逐章深挖矩阵的入口;段 1(10-19)核心机制主线——`glm_5v_turbo_analysis` 是唯一的第二款旗舰模型独立条目;段 2(20-29)深潜/专题——GLM-5 逐章深挖矩阵,按论文章节顺序排列(架构→数据→训练 infra→后训练→Agentic RL→训练稳定性→低精度/国产芯片,详见下方「四之补」表)。

| 页面 | 层次 | 核心主题 |
|------|------|---------|
| [[01_glm_5_analysis]] | 概要总览(段 0) | GLM-5 论文概要,7 篇逐章深挖的入口 |
| [[10_glm_5v_turbo_analysis]] | 核心机制(段 1) | GLM-5V-Turbo:原生多模态 Agent,CogViT + MMTP + 30+ 任务联合 RL |
| [[11_glm_5_1_5_2_analysis]] | 核心机制(段 1) | GLM-5.1/5.2:骨架逐字段不变,IndexShare 换 1M 上下文 |
| [[12_glm_5_3_flash_analysis]] | 核心机制(段 1) | GLM-5.3-Flash:换底座,KDA+DSA 混合 + mHC + 原生多模态 |
| [[20_glm5_architecture_deepdive]] | 深潜(段 2) | §2.1 模型结构:规模/MLA·Muon Split·MLA-256·MTP·DSA·高效注意力消融 |
| [[21_glm5_data_deepdive]] | 深潜(段 2) | §2.2–2.3 预训练/中训练/长上下文数据 |
| [[22_glm5_training_infra_deepdive]] | 深潜(段 2) | §2.4 训练 AI Infra:显存五件套 + 并行效率 |
| [[23_glm5_posttraining_deepdive]] | 深潜(段 2) | §3.1–3.5 后训练:SFT/Reasoning RL/General RL/跨阶段蒸馏 |
| [[24_glm5_agentic_rl_deepdive]] | 深潜(段 2) | §3.6+§4 RL Infra:slime/全异步解耦 RL/环境扩展 |
| [[25_glm5_training_stability_deepdive]] | 深潜(段 2) | 训练稳定性:跨章主线,失配 × 噪声 × 故障 |
| [[26_glm5_low_precision_chip_deepdive]] | 深潜(段 2) | §2.4.3+§3.6.2+§5 低精度+国产芯片:INT4 QAT→FP8→W4A8 |
| [[27_glm_5_4_depth_accounting_analysis]] | 深潜(段 2) | GLM-5.3 到 5.4 的参数复用与深度核算 |

---

## 一、GLM 模型家族

| 模型 | 发布时间 | 参数量 | 核心能力 | arXiv |
|------|---------|--------|---------|-------|
| **GLM-130B** | 2022.10 | 130B | 首个双语开源 LLM | 2210.02414 |
| **ChatGLM/GLM-4** | 2024.06 | - | 消费级部署，多轮对话 | 2406.12793 |
| **CodeGeeX** | 2023.06 | - | 代码生成，多语言 | 2306.03078 |
| **CogView** | 2021.05 | - | 文本到图像生成 | 2105.13290 |
| **CogVideo** | 2022.04 | - | 文本到视频生成 | 2204.14230 |
| **CharacterGLM** | 2023.11 | - | 角色扮演对话 | 2311.16832 |
| **GLM-4 Voice** | 2024.12 | - | 语音理解与生成 | 2412.02612 |
| **GLM-TTS** | 2025.12 | - | 文本到语音合成 | 2512.14291 |
| **GLM-5** | 2026.02 | 744B/40B | Vibe Coding → Agentic Engineering | 2602.15763 |
| **GLM-5.1** | 2026.04 | 753.9B/40B | 长时程 agentic 编码 | 无独立报告 |
| **GLM-5V-Turbo** | 2026.04 | - | 原生多模态 Agent | 2604.26752 |
| **GLM-5.2** | 2026.06 | 753.3B/40B | IndexShare + 1M 上下文 | 无独立报告 |
| **GLM-5.3-Flash** | 2026.08 | 321.3B/18B | 首个原生多模态、稀疏×线性混合新底座 | 无独立报告 |

---

## 二、技术演进时间线

```
2021.05  CogView
    │      └── 文本到图像生成
    │
2022.04  CogVideo
    │      └── 文本到视频生成
    │
2022.10  GLM-130B
    │      └── 首个中英双语开源 LLM
    │      └── 130B 参数
    │
2023.06  CodeGeeX
    │      └── 多语言代码生成
    │
2023.11  CharacterGLM
    │      └── 角色扮演对话系统
    │
2024.06  ChatGLM / GLM-4
    │      └── 消费级部署优化
    │      └── 多轮对话能力
    │
2024.12  GLM-4 Voice
    │      └── 语音理解与生成
    │
2025.12  GLM-TTS
    │      └── 文本到语音合成
    │
2026.02  GLM-5
    │      └── 744B/40B MoE (256 专家)
    │      └── DSA 稀疏注意力
    │      └── 异步 RL 基础设施
    │      └── 28.5T tokens 预训练
    │      └── Muon Split + MLA-256
    │      └── 国产 GPU 全栈适配
    │
2026.04  GLM-5.1
    │      └── 754B 参数
    │      └── 最新迭代
    │
2026.04  GLM-5V-Turbo
    │      └── 原生多模态 Agent
    │      └── CogViT 视觉编码器
    │      └── MMTP 多模态多 Token 预测
    │      └── 30+ 任务联合 RL
    │      └── ImageMining 基准
    │
2026.06  GLM-5.2
    │      └── 骨架与 5.1 逐字段相同
    │      └── IndexShare:78 层仅 21 层建全索引
    │      └── rope_theta 1e6 → 8e6，1M 上下文
    │
2026.08  GLM-5.3-Flash
           └── 全新底座（newly trained base）
           └── 45 层 = 34 KDA + 11 DSA（3:1）
           └── mHC（hc_mult=4 / sinkhorn=20）
           └── 321.3B/18B，FP8，原生多模态
```

---

## 三、核心技术栈

### 3.1 架构演进

```
GLM-130B (Dense)
    │
    ▼
GLM-4 (优化部署)
    │
    ▼
GLM-4.5 (MoE, ARC 能力统一)
    │
    ▼
GLM-5 (744B/40B MoE)
    ├── Muon Split: per-head 正交化
    ├── MLA-256: head dim 192→256
    ├── MTP 参数共享 (3 层)
    ├── DSA 稀疏注意力
    └── 256 专家，8 激活
    │
    ▼
GLM-5.1 (753.9B)
    │
    ├──▶ GLM-5V-Turbo (多模态支线)
    │      ├── CogViT (两阶段预训练)
    │      ├── MMTP (多模态 MTP)
    │      └── 30+ 任务联合 RL
    │
    ▼
GLM-5.2 (753.3B) — 骨架不变
    └── IndexShare + 1M 上下文
    │
    ▼
GLM-5.3-Flash (321.3B/18B) — 换底座
    ├── KDA 线性注意力 × 34 层
    ├── DSA 稀疏注意力 × 11 层
    ├── mHC 流形约束超连接
    └── 原生多模态 + FP8
```

### 3.2 训练基础设施

```
GLM-5 训练基础设施:
├── 内存优化
│   ├── Flexible MTP placement
│   ├── Pipeline ZeRO2 gradient sharding
│   ├── Zero-redundant Muon communication
│   ├── Pipeline activation offloading
│   └── Sequence-chunked output projection
│
├── 并行优化
│   ├── Efficient deferred weight gradient
│   └── Efficient long-sequence training
│
└── 精度
    └── INT4 QAT (bitwise-identical)
```

### 3.3 RL 框架

```
GLM-5 RL 框架:
├── Reasoning RL
│   ├── GRPO + IcePop
│   ├── 训练-推理不匹配缓解
│   └── 混合领域 (数学+科学+代码+TIR)
│
├── Agentic RL
│   ├── 异步解耦框架
│   ├── TITO gateway
│   ├── Direct Double-sided Importance Sampling
│   └── 10K+ SWE + Terminal + Search 环境
│
├── General RL
│   ├── Foundational correctness
│   ├── Emotional intelligence
│   └── Task-specific quality
│
└── On-Policy Cross-Stage Distillation
    └── 防止灾难性遗忘
```

---

## 四、GLM-5 关键技术

### 4.1 Muon Split

**问题**：MLA 的 576 维 latent KV-cache 在 Muon 优化器下无法匹配 GQA-8 性能。

**方案**：将 up-projection 矩阵按头拆分，独立正交化。

**效果**：MLA 性能匹配 GQA-8，训练过程**无需 logits clipping**。

### 4.2 DSA 稀疏注意力

通过 Continued Pre-Training 从 dense 转换：
- Warmup: 1000 steps
- Sparse Adaptation: 20B tokens
- 注意力计算减少 **1.5-2×**
- **无损**：唯一可应用于所有层的高效注意力方案

### 4.3 国产 GPU 适配

- 华为 Ascend、摩尔线程、海光、寒武纪、昆仑芯、沐曦、燧原
- 从底层 kernel 到上层推理框架全栈优化

---

## 四之补、GLM-5 论文深挖页矩阵

> 对论文 arXiv 2602.15763v2 的逐章机制级深挖，每页均按「原理 / 效果 / 为什么」展开并配 SVG→PNG 流程图；概要总览见 [[01_glm_5_analysis]]。

| 维度 | 深挖页 | 覆盖章节 |
|------|--------|---------|
| 概要总览 | [[01_glm_5_analysis]] | 全文 |
| 模型结构 | [[20_glm5_architecture_deepdive]] | §2.1 规模/MLA·Muon Split·MLA-256·MTP·DSA·高效注意力消融 |
| 数据 | [[21_glm5_data_deepdive]] | §2.2–2.3 预训练/中训练/长上下文数据 |
| AI Infra（训练） | [[22_glm5_training_infra_deepdive]] | §2.4 显存五件套 + 并行效率 |
| 后训练 | [[23_glm5_posttraining_deepdive]] | §3.1–3.5 SFT/Reasoning RL/General RL/跨阶段蒸馏 |
| AI Infra（RL） | [[24_glm5_agentic_rl_deepdive]] | §3.6+§4 slime/全异步解耦 RL/环境扩展 |
| 训练稳定性 | [[25_glm5_training_stability_deepdive]] | 跨章主线：失配 × 噪声 × 故障 |
| 低精度 + 国产芯片 | [[26_glm5_low_precision_chip_deepdive]] | §2.4.3+§3.6.2+§5 INT4 QAT→FP8→W4A8 |

---

## 五、GLM-5V-Turbo 关键技术

### 5.1 CogViT 视觉编码器

| 阶段 | 方法 | 关键配置 |
|------|------|---------|
| Stage 1 | 蒸馏式掩码图像建模 | SigLIP2 + DINOv3 双教师, 35% 掩码, Muon |
| Stage 2 | 对比式图文预训练 | NaFlex 可变分辨率, 64K batch, 80 亿图文对 |

### 5.2 MMTP 多模态多 Token 预测

采用 `<|image|>` 共享 token 方案：
- 无需跨 pipeline 传播视觉 embedding
- 兼容 sequence/context parallelism
- 训练 loss 更低，收敛更稳定

### 5.3 联合多模态 RL

30+ 任务类别联合优化，感知/推理/Agent 能力全面提升：
- 2D grounding: +4.8%
- 视频理解: +5.6%
- 3D grounding: +7.7%
- OCR: +4.2%
- 图表理解: +7.7%
- GUI Agent: +4.9%

---

## 六、关键论文索引

| 论文 | arXiv | Wiki 页面 |
|------|-------|----------|
| GLM-130B | 2210.02414 | 待摄入 |
| ChatGLM/GLM-4 | 2406.12793 | 待摄入 |
| CodeGeeX | 2306.03078 | 待摄入 |
| CogView | 2105.13290 | 待摄入 |
| CogVideo | 2204.14230 | 待摄入 |
| CharacterGLM | 2311.16832 | 待摄入 |
| GLM-4 Voice | 2412.02612 | 待摄入 |
| GLM-TTS | 2512.14291 | 待摄入 |
| **GLM-5** | **2602.15763** | **[[01_glm_5_analysis]]**（概要）· 7 篇逐章深挖见 [§四之补](#四之补glm-5-论文深挖页矩阵) |
| **GLM-5V-Turbo** | **2604.26752** | **[[10_glm_5v_turbo_analysis]]** |

---

## 七、知识缺口

以下 raw 文件尚未摄入到 wiki：

- GLM-130B (2210.02414) — 首个双语开源 LLM
- ChatGLM/GLM-4 (2406.12793) — 消费级部署
- CodeGeeX (2306.03078) — 代码生成
- CogView (2105.13290) — 文本到图像
- CogVideo (2204.14230) — 文本到视频
- CharacterGLM (2311.16832) — 角色扮演
- GLM-4 Voice (2412.02612) — 语音
- GLM-TTS (2512.14291) — TTS

---

## Related Pages

- [[01_theory/index]]
- [[01_theory/01_models/moonshot_kimi/index]]
- [[01_theory/01_models/deepseek/index|DeepSeek]] — DSA 与 mHC 的来源厂商
- [[02_engineering/02_train_frameworks/megatron-lm/index]]
