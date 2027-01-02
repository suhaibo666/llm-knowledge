# 模型演进与 AI 基础设施研究

从[模型家族索引](../../../wiki/01_theory/01_models/index.md)查正文。这里记录选题、来源和未解决的问题。[2027 年 1 月 2 日复核](2027-01-02.md)补齐 Gemini 模型依赖与评测协议。[2027 年 1 月 1 日复核](2027-01-01.md)补充长推理训练。初次核对见 [2026 年 12 月 31 日记录](2026-12-31.md)。表中各行只表示列出的主题已解读，其他章节仍可继续补读。

| 想解决的问题 | 本轮正文 | 下一步的原始材料 |
|---|---|---|
| 权重复用后如何数执行成本 | [GLM-5.3 与 5.4](../../../wiki/01_theory/01_models/zhipu_glm/27_glm_5_4_depth_accounting_analysis.md) | [ChatGLM 到 GLM-4](../../../raw/01_theory/01_models/zhipu_glm/ChatGLM_GLM4-2406.12793.md) |
| 参数量、查表与上下文如何分开核算 | [Qwen4 与 Flash-Next](../../../wiki/01_theory/01_models/alibaba_qwen/13_qwen4_35b_analysis.md) | [Qwen2-VL](../../../raw/01_theory/01_models/alibaba_qwen/Qwen2_VL-2409.12191.md)、[Qwen3-Omni](../../../raw/01_theory/01_models/alibaba_qwen/Qwen3_Omni-2509.17765.md) |
| 配置没变，任务为何能提前结束 | [DeepSeek V4.1 Flash 1214](../../../wiki/01_theory/01_models/deepseek/32_deepseek_v41_flash_1214_analysis.md) | [首发技术报告](../../../raw/01_theory/01_models/deepseek/DeepSeek_V4_1_Flash_20260910.md)和两次更新的编码说明 |
| 联合训练会怎样改变采样分布 | [Kimi K3.1 Pro](../../../wiki/01_theory/01_models/moonshot_kimi/16_kimi_k31_pro_analysis.md) | [Kimi Audio](../../../raw/01_theory/01_models/moonshot_kimi/Kimi_Audio-2504.18425.md)、[K3 报告](../../../raw/01_theory/01_models/moonshot_kimi/Kimi_K3_Technical_Report_2026-07-28.md) |
| 长回答怎样训练，稀疏注意力怎样选块 | [MiniMax-01 到 M1](../../../wiki/01_theory/01_models/minimax/11_minimax_m1_long_reasoning_analysis.md)、[M3 深读](../../../wiki/01_theory/01_models/minimax/10_minimax_sparse_attention_analysis.md) | [M1 的评测基线](https://arxiv.org/pdf/2506.13585v1#page=13)与 [M3 的长文对照](https://arxiv.org/pdf/2606.13392v2#page=12)，待统一条件 |
| 增加训练计算与增加测试预算能否等价比较 | [OpenAI 从 GPT-4 到 Astra](../../../wiki/01_theory/01_models/openai/10_openai_scaling_reasoning_analysis.md) | [GPT-4o](../../../raw/01_theory/01_models/openai/GPT4o_System_Card-2410.21276.md)、[o1](../../../raw/01_theory/01_models/openai/OpenAI_o1_System_Card-2412.16720.md) |
| 研究长度、产品窗口和任务质量如何对应 | [Gemini 1.5、Argon 与 Helium](../../../wiki/01_theory/01_models/google/10_gemini_context_analysis.md) | [1.5 报告](../../../raw/01_theory/01_models/google/Gemini_1.5_Technical_Report-2403.05530.md)、[Helium 评测说明](https://storage.googleapis.com/deepmind-media/gemini/gemini_helium_model_evaluation.pdf)，待同预算成本对照 |
| 为什么改变执行器就能反转排名 | [Anthropic Claude 5.6](../../../wiki/01_theory/01_models/anthropic/10_claude_programbench_analysis.md) | [Claude 3 模型卡](../../../raw/01_theory/01_models/anthropic/Claude_3_Model_Card.md)和新版长任务对照 |

## 每日工作

1. 在仓库根目录激活文档环境，运行 `python -m tools.evaluations.models --scan`。它只读五家开放权重组织各最近修改的 20 个仓库及四个官方页面，与 [上次观察](observed.json) 比较。新条目、同名修订、移出窗口分开处理。移出不等于撤回，修改提交可能只改了说明。入口为空或不可用时标记未核实，不能据此写“无变化”。
2. 对八家逐一检索官网、论文、技术博客、模型卡、系统卡、版本说明，核查旧链接的原地修订。按来源版本去重。目录扫描看不到同地址正文变化、未发布权重的模型和所有论文。同一团队多次转载只算一条证据。每日还查一个不限厂商的方向，沿引用或反例发现新模型与方法。
3. 每天从[待研究问题](families.json)挑一个证据充分的缺口，优先影响已有结论的修订，其次按上次实质复核日期轮转。新报告和历史补读分别排队，每周至少安排两次历史补读。原推理雷达的五条上限单独计算。没有新发布时仍可以深读旧报告。
4. 将影响判断的材料和舍弃理由记入本目录日期记录。有变动才写。记录新版本、基线、改变的结论、决定性的图表或配置字段、反例、归属和下一次核验条件。先判断是否属于架构、训练数据、优化、评测协议或部署变化，再决定更新哪篇。只有线索的材料保留为待核。确认差异已分类后运行 `python -m tools.evaluations.models --record`，核对本次输出和暂存差异，如同时出现未审查的新项，补核再归档。观察快照只记发现进度。
5. 选题能回答技术决策，有可定位的一手证据和明确适用边界时，按仓库技能进正文。保留旧基线与相反结果，补来源、实例、失效条件、相邻领域链接、索引和变更日志。模型卡不能单独证明训练配方。厂商基准单独标注。涉及已有模型的增补无需等待新专题名额。重大目录变动沿用仓库协议。
6. 执行 `python -m tools.evaluations.models`。它校验家族、正文证据和待研究问题，用现有检索器在模型域回放问题。只有读过原件并记录结论才推进 reviewed，单纯扫描不刷新。周日复核逾期项、资料更正、漏召回和待补的历史谱系。沿用[双端归档规则](../inference/README.md)，每次合并报告新增正文、更新、候选、待核和验证失败。

## 开放探索轮转

| 时间 | 除八家外优先跟踪的方向 |
|---|---|
| 周一 | 数据质量、合成数据、预训练配比及规模规律 |
| 周二 | 模型架构、记忆、稀疏与长上下文 |
| 周三 | 后训练、强化学习、蒸馏、奖励与评估 |
| 周四 | 多模态、语音、视频、世界模型和具身任务 |
| 周五 | 训练基础设施、精度、并行、芯片及编译器 |
| 周六 | 智能体、工具、推理服务及成本 |
| 周日 | 可复现性、评测污染、负面结果和版本漂移 |

遇到会改变现有结论的报告当日优先处理。此表分配搜索精力，八家是必查范围，其他高价值来源照常纳入。正文归现有功能树。以下游决策跨域阅读时，从模型变化接到[训练侧的样本消费](../../../wiki/02_engineering/04_posttrain_frameworks/34_agent_rl_scheduling_guide.md)或[服务侧的关键路径](../../../wiki/01_theory/05_inference/42_inference_critical_path_guide.md)。
