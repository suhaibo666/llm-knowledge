---
title: "AgentRL 调度：从工具等待到有效训练组"
---

# 智能体强化学习（AgentRL）调度：从工具等待到有效训练组

## 先看一次调度决定

1. [[34_agent_rl_scheduling_guide|工具返回后，下一批该跑谁]] 用一个设备槽和两个组比较先交付一组与尽快清空队列。
2. [[24_agentic_rl_algorithm_analysis|轨迹和组的算法语义]] 确定什么时候必须等齐同一提示的样本。
3. [[18_verl_agent_loop_reward_runtime_analysis|工具调用与奖励]] 从普通批和异步入口找出实际等待点。

## 工具还没返回，缓存该不该搬

4. [[22_kv_tiering_transfer_analysis|前缀恢复成本]] 分清缓存命中、传输提交与可读。
5. [[14_verl_rollout_runtime_analysis|中断与续生成]] 检查重试、在途请求和版本跨度。
6. [[23_dora_multi_version_rollout_analysis|迁移与长尾]] 对照同一版本内迁移与继续占用旧实例的代价。

## 设备有空，能不能再开一组

7. [[21_areal_async_architecture_analysis|版本与准入预算]] 判断多出来的并发槽能否转换为样本名额。
8. [[25_on_policy_off_policy_staleness_analysis|样本陈旧度]] 比较等待时间、权重版本和实际优化步。
9. [[30_slime_rollout_optimization_analysis|生产与消费对照]] 核对有效组吞吐和训练端等待，识别瓶颈是否已转移。
10. [[courses/rollout_consistency|一致性检查]] 在允许续生成、迁移或换权重之前，检查策略身份和缓存失效。
