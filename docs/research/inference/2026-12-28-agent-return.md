# AgentRL 组调度复核 · 候选窗口扩大后谁真正受益

**建议给 [F34 §4](../../../wiki/02_engineering/04_posttrain_frameworks/34_agent_rl_scheduling_guide.md) 补一组反例。** 同一提示下的必要轨迹都结束，只能说明组已完成。开启奖励过滤、限制策略年龄后，训练端还要看组是否合格。若按完成顺序取用，额外候选能绕过慢组，代价是额外的缓存、工具和验证资源。应测到第 N 个可消费组，并另计包含权重切换的完整周期。

## 1. 两个不能合并的计时窗口

[Nebius 的工程报告](https://nebius.com/blog/posts/in-agentic-rl-faster-tokens-are-not-enough)在四个 B300 节点上运行 GLM-5.2。以下只摘录 Terminal-Bench 工作负载，均为团队报告数据，未在本地复现。

| 观察 | 直接可比的条件 | 仍不能推出 |
|---|---|---|
| 固定权重，收集 8 组、每组 32 条轨迹 | 报告的起点为 512 条候选、591.8 秒，最后一项为 2048 条候选、196.1 秒 | 不能把全部差值归给窗口大小。路由和沙箱放置也变了，且不含换权重 |
| 已有路由与沙箱放置，候选从 1024 增至 2048 | 两行收集时间为 303.0 与 196.1 秒，可作为扩大候选窗口的线索 | 没有相同轨迹和资源明细，不能断言在任意缓存预算下继续扩大都有效 |
| 采样与下一次权重切换合计 | 最快报告值 240.1 秒，四个引擎保留三个生成，允许落后 8 版 | 与四引擎全停且允许落后 4 版同时改变两个因素。该周期内仅等了 43.3 秒就凑足一批，部分轨迹此前已完成，不能据此计算全新轨迹生成率 |

## 2. 有限窗口的反例

以下只用手工构造的时间点。每组两个成员，要求两组才能开训。假定没有其他在途结果，时间零开始，完成时刻已经包含工具和打分，不含消费后的训练时间。只取通过以下两道门的完整组：有限奖励的极差大于 0.000001，且使用时落后不超过一版。后者是此例设定。当前版本固定为 8。

| 组 | 完成秒 | 两个奖励 | 采样版本 | 结果 |
|---|---:|---|---:|---|
| A | 3 | 1、1 | 8 | 完整，同分被过滤 |
| B | 4 | 0、1 | 6 | 完整，超龄 |
| C | 6 | 0、1 | 7 | 第一个合格组 |
| D | 9 | 1、0 | 8 | 第二个合格组 |

只看完成会在第 4 秒报满，真实可开训时刻为第 9 秒。若超发一组 E，在第 5 秒以版本 8 和奖励 0、1 完成，且不影响其他组，可将开训提前到第 6 秒。若 E 竞争缓存令 C 延到第 11 秒、D 保持第 9 秒，则第二个合格组变成 D，开训仍在第 9 秒。若提前交付持续偏向某类任务，比较相同提示分布下的入组率、超时率和奖励直方图，不能只看速度。

- [AReaL f5abfc05](https://github.com/areal-project/AReaL/commit/f5abfc05552b19eeffb27fae8d735dff5d2a7c46) 的 Terminal-Bench 样例配置开启 filter_mixed_rewards，train.py 才接入 [filter_mixed_reward_group](https://github.com/areal-project/AReaL/blob/f5abfc05552b19eeffb27fae8d735dff5d2a7c46/examples/terminal_bench/harbor/collection.py)。它先取原始奖励，缺失时取 rewards。空数组或非有限值触发契约错误，同分则进入连续拒绝计数。此规则不代表所有强化学习算法。
- [RampMeter 第 6 节](https://arxiv.org/pdf/2612.38927v1#page=9) 根据开放会话预期需求延迟新会话，已计入的老会话后续调用直接回调度器。对训练系统的启发是同时检查额外候选的前缀占用与版本准入。论文没有跑上表的组合策略，不能从服务目标达标率推出训练收益。

## 3. 换权重时的另一道门

[verl a0a9541f](https://github.com/verl-project/verl/commit/a0a9541f76bfe1200276d1d2d6eca6f9f4e98d84) 的 finish_replicas_after_drain 依次汇集所有副本排空调用、支持断连的副本断连调用、最终休眠或释放调用。基类 drain_requests 可直接返回，必须沿具体后端继续查。test_sleep_drains_then_disconnects_ascend_peers_before_engine_sleep 使用替身记录顺序，不能证明任意远端键已经失效。[verl 8cbf2fe2](https://github.com/verl-project/verl/commit/8cbf2fe24c5eaf359170a88ca4c6ef715411b9d3) 进一步区分拒绝新到请求与等待恢复。旧前缀能否被重用和已完成组是否仍有效需要单独判定。

**维护范围**：原页保留 254a23ed 和 b23fa6cf 两个固定实现。补充教学计数、完成顺序反例和一次只改变一个条件的验收表。此处新版样例仅用来核证反例，不能回填为旧版默认行为。复核待补题可问“缓存争用使 C 延后时，第几个组决定开训？”。相邻页面为 [组级算法](../../../wiki/01_theory/04_posttraining/24_agentic_rl_algorithm_analysis.md)、[策略年龄](../../../wiki/01_theory/04_posttraining/25_on_policy_off_policy_staleness_analysis.md)与[外部缓存清理](../../../wiki/02_engineering/03_infer_frameworks/vllm/22_vllm_disaggregated_kv_serving_analysis.md)。未执行设备实验或上游测试。
