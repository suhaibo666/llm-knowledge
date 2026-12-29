# 从完整组到可用组 · 维护复核

[前一日的核证](2026-12-28-agent-return.md)拆出了组完成、合格、实际消费三个边界。此次将可手算的例子归入 [AgentRL 调度 §4](../../../wiki/02_engineering/04_posttrain_frameworks/34_agent_rl_scheduling_guide.md)，未改 verl 和 AReaL 旧基线。专题来源各自能支撑的结论不同，不能据此声称某个框架已经实现了组合方案。

| 问题 | 复核与边界 |
|---|---|
| 按完成次序取样一定更好吗 | [Nebius 报告](https://nebius.com/blog/posts/in-agentic-rl-faster-tokens-are-not-enough)区分候选窗口、固定权重下的收集和包含发布的周期。只算最后的等待会漏去上一周期已生成的样本。若系统要求相同训练顺序，应另查今日的 [verl/9573](../../radar/inference/2026-12-29.md)，不能把允许重排当作默认前提。 |
| 能否直接把完成数换成训练组数 | [AReaL 样例](https://github.com/areal-project/AReaL/blob/f5abfc05552b19eeffb27fae8d735dff5d2a7c46/examples/terminal_bench/harbor/collection.py)优先读取原始奖励。启用混合奖励过滤后，同分组会被筛掉。版本门是本例附加条件。 |
| 应不应该多开一个组 | [RampMeter §6](https://arxiv.org/pdf/2612.38927v1#page=9)控制新会话准入以保护已计入需求的会话。[MIA §3.4](https://arxiv.org/pdf/2612.33167v1#page=6)考虑其他会话的受损程度。二者提供资源竞争的依据，没有验证本例的训练效果。 |
| 暂停后重试能否复用先前状态 | [verl/8645](https://github.com/verl-project/verl/commit/a0a9541f76bfe1200276d1d2d6eca6f9f4e98d84)按副本调用排空与断连，基类排空允许空操作。[verl/9545](https://github.com/verl-project/verl/commit/8cbf2fe24c5eaf359170a88ca4c6ef715411b9d3)区分等待与拒绝。恢复后应核对同一轨迹的尝试和版本，不能用断连证明缓存已失效。 |

## 回归

R16 从组内奖励与到达时刻计算第二个合格组，R17 让版本发布夹在入队与消费之间。test_complete_groups_can_expire_before_consumption 从正文读取四组输入，重新计算三种选择次序和版本变化的负例。结果为不增发 9 秒、无竞争增发 6 秒、挤占缓存时 9 秒。按第 7 秒更新的反例，给定记录内无法组成两组合格样本。以上均为教学回放，无硬件或训练实测。

下一次评估窗口大小时，固定提示池、起始库存、版本门、工具时长和奖励过滤，报告每类任务的合格率、被选中的比例和最老等待。若按组完成顺序取样提高吞吐但长期排除慢任务，应同时报告任务构成变化。
