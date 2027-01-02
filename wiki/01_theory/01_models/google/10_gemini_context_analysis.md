---
title: "Gemini 的多模态长上下文从检索到任务完成"
---

# Gemini 的多模态长上下文从检索到任务完成

> **主题**：对照 Gemini 1.5 的实验与 Argon 经 Carbon、Hydrogen 到 Helium 的公开谱系。区分实验长度、服务窗口、任务质量和工具环境。
> **适用范围**：技术报告、官方模型卡和评测方法。模型依赖与实际沿用的权重需分别取证。
> **最近更新**：2027-01-02。沿模型卡核对三代依赖与两份评测说明。算例为推导，未复跑厂商评测。

## 为什么 10M 的研究记录和 1M 的服务窗口可以同时成立

[Gemini 1.5 技术报告 v5 图 1、§5.2.1](https://arxiv.org/pdf/2403.05530v5)将一条可辨认的信息放入长资料，改变资料总长度及信息所在深度，检查能否找回。文本、音频和视频的扩展实验分别到约 1000 万、970 万和 990 万词元。图中的轴同时检验距离与位置，材料中间的信息也必须能找到。

这类实验回答给定线索能否定位。考虑一段会议记录，第一次提到预算 100 万，最后一次修订为 80 万，中间还有一段解释适用日期。模型可能分别找回三个片段，却把新预算用于旧日期。检索成功、跨段关联、执行规则和长输出维持一致是四个可分离的能力。

## 哪些训练和架构事实可以归给具体型号

[Gemini 4 Argon 模型卡](https://deepmind.google/models/model-cards/gemini-4-argon/)在 Architecture、Model Data 和 Implementation 中披露原生多模态的稀疏混合专家（MoE）Transformer，预训练材料含文本、代码、图像和音视频，后续使用能利用多步推理等数据的强化学习。训练采用张量处理器（TPU）、JAX 和 Pathways。专家总数、每词激活数及跨设备交换量无法从这些信息求得。

沿着 [Helium 模型卡](https://deepmind.google/models/model-cards/gemini-helium/)的引用回查，能把架构和训练资料追溯到 Argon。关键在于每次引用究竟回答了什么问题。

| 官方原件（按 PDF 页序） | 型号依赖 | 可直接从该卡核实的边界 |
|---|---|---|
| [Carbon，第 2–3 页](https://storage.googleapis.com/deepmind-media/Model-Cards/Gemini-4-Carbon-Model-Card.pdf#page=2) | 基于 Argon | 架构、训练集、数据处理和软硬件均指向 Argon。声明输入输出合计上限 1M |
| [Hydrogen，第 2–3 页](https://storage.googleapis.com/deepmind-media/Model-Cards/Gemini-4-Hydrogen-Model-Card.pdf#page=2) | 从 Carbon 适配 | 训练信息继续引用 Carbon。同步输出默认上限 64K，另列后台长解码 |
| [Helium，第 2–3 页](https://storage.googleapis.com/deepmind-media/Model-Cards/Gemini-Helium-Model-Card.pdf#page=2) | 从 Gemini 4 Hydrogen 适配，简称 Hydrogen | 同步输出默认上限 128K，输入输出合计仍为 1M |

这条引用链能解释为什么读 Helium 时还要看 Argon 的多模态数据、去重和质量过滤。它没有提供逐代的结构差分、重新训练比例或相同硬件上的成本对照。即使一个衍生型号能用更少输出词元完成任务，也可能来自训练、解码策略或停止规则变化。缺少同任务、同预算的分项对照，无法据此反推专家数量、量化精度或芯片利用率。

## 统一窗口是输入和输出共同使用的预算

Helium 卡片的 Inputs 和 Outputs 同时写出约 1M 的合并窗口、同步默认至多 128K 输出和后台长解码能力。按 1M 近似为 1000K，若输入已经占 940K，就只剩约 60K 给新增内容。系统提示、工具回传和历史对话也在占预算。异步执行能改变提交和等待方式，无法由此得到 1M 输入再加 1M 输出。

多模态请求需要使用目标服务的切分规则计数。音视频时长相同，采样密度、分辨率和压缩方式不同，转换后的词元数可以不同。把研究报告里某个小时数直接写入在线准入规则会丢掉这些条件。

### 同一个智能体何时能用上额外的 64K

按上面的近似计数，设下一次同步调用开始时，提示、历史和工具结果已经占用 900K。Hydrogen 可留给回答的上限约为 min(64K, 100K) = 64K，Helium 约为 min(128K, 100K) = 100K。此时多出来的是 36K。如果当前输入已经占到 940K，两者都只剩约 60K。即使后者的同步输出限额翻倍，任务也可能没有增加任何可用空间。

再假设当前轮需要为下一次返回的工具结果预留 40K，且下一轮要原样带回本轮回答。在 900K 的起点，当前回答就只宜占用约 60K，还未计其他协议开销。服务端可以接受更长输出，智能体却可能需要更早结束当前轮。追查任务超限时，要分别保留每轮请求的实际输入、设置的答复上限、工具返回长度和压缩触发点。[[16_kimi_k31_pro_analysis|Kimi 的 BrowseComp 设置]]给出了执行器提前压缩历史的例子。

## 同一张评测表可以拆出两种变化

[Helium 卡片，2026-12，Evaluation Results](https://deepmind.google/models/model-cards/gemini-helium/)给出两套执行器下的 SWE-sweep 成绩。保持一条轴固定后再相减。

| 执行器 | Hydrogen | Helium | 同名执行器下的表内差值 |
|---|---:|---:|---:|
| mini-SWE | 5.3% | 9.1% | +3.8 个百分点 |
| Antigravity CLI | 13.5% | 18.9% | +5.4 个百分点 |

如果拿对角线 18.9 减 5.3，会得到 13.6 个百分点，其中混入了执行器差异。同一 Helium 在两行相差 9.8 个百分点。同表 GraphWalks 在 256K 到 1M 区间考察广度优先搜索，报告的是查准率与召回率的调和平均（F1）。它和 1.5 单条线索命中率的分母、任务和长度分布都不同。

### 把表头还原成试验条件

[Hydrogen 评测说明第 2 页](https://storage.googleapis.com/deepmind-media/gemini/gemini_4_hydrogen_model_evaluation.pdf#page=2)写明 SWE-sweep 使用 Antigravity CLI 1.4.8 和安全过滤。[Helium 评测说明第 2 页](https://storage.googleapis.com/deepmind-media/gemini/gemini_helium_model_evaluation.pdf#page=2)给出两种执行器的来源。

- Antigravity CLI 一行由 Google 评测两代模型，统计按子任务加权的奖励。新表没有在这一条中重申旧版执行器的精确版本，不能直接把两次发布的测量视作相同运行。
- mini-SWE 一行在 100 个任务上按子任务加权。Hydrogen 最高推理档引用公开榜单，较低档和 Helium 由团队自行评测。默认每个模型报告所测推理档中得分最高的档位，除非单项另有说明。仅凭表中一个数字无法确定两代使用了相同计算预算。

因此，表中的差值可以提出复测问题。若要回答“升级是否更划算”，应固定任务、执行器版本、工具权限、推理档、超时和重试策略，分别统计总费用、通过的任务数及任务延迟分位数。分子计入失败尝试的费用。若只提供子任务奖励，保留该口径，除非另有完整任务验收规则，不能把 18.9% 写成每百项完成约 19 项。

## 一次答对与连续五次都答对

[Helium 评测说明第 3 页](https://storage.googleapis.com/deepmind-media/gemini/gemini_helium_model_evaluation.pdf#page=3)还限定了两个容易混读的指标。GraphWalks 评测 200 道长度在 256K 到 1M 之间的图遍历问题，表中 Helium 的 86.8% 为集合预测 F1，不能解释成最长长度桶的完整任务成功率。AutomationBench 采用 Pass^5，在 100 个任务中统计五次试验都通过的比例，Helium 和 Hydrogen 分别为 52% 和 44%。

做一个不依赖独立性假设的反例。两套系统各跑 100 题，每题五次，共 500 次。甲有 80 题五次全对，另 20 题全错。乙每题都答对四次。两者单次尝试合计都对了 400 次，但甲的 Pass^5 是 80%，乙为 0%。若改为五次中至少一次成功，甲为 80%，乙为 100%。是否允许失败后重试会改变选型结论。没有逐题记录，不能把全通过率开五次方当作单次成功率。

读下一份长上下文报告时，先找长度与位置分桶，再看需要关联多少条独立证据，最后看工具和输出预算是否一致。缺少这些条件，只能登记其在指定任务中的结果。

## Related Pages

- [[40_inference_benchmarking_guide]] — 统一发压、失败请求和耗时分母。
- [[long_context_scaling_law_analysis]] — 长上下文的预测损失和有效信息。
- [[16_kimi_k31_pro_analysis]] — 智能体何时压缩历史。
- [[10_claude_programbench_analysis]] — 剩余预算对提交行为的影响。
