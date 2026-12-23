---
title: "RL rollout 一致性：从权重发布到逐词复现"
---

# 强化学习（RL）rollout 一致性：从权重发布到逐词复现

## 第一段 · 样本到底来自哪个策略

1. [[25_on_policy_off_policy_staleness_analysis|策略版本与样本年龄]] 区分行为策略、旧策略和当前训练策略。
2. [[14_verl_rollout_runtime_analysis|verl 生成请求的生命周期]] 追踪中断续生成时一条轨迹跨过了哪些更新。
3. [[23_dora_multi_version_rollout_analysis|DORA 多版本调度]] 对照同版本迁移和中间换权重的不同假设。

## 第二段 · 哪些状态需要随权重一起切换

4. [[21_verl_weight_publication_analysis|权重发布]] 核对完整发布和增量发布各自的前提。
5. [[25_vllm_weight_transfer_online_update_analysis|在线权重更新]] 检查暂停、加载和恢复流量的边界。
6. [[22_vllm_disaggregated_kv_serving_analysis#10. 权重更新、后台 job 与真正清空的边界|外部缓存清理]] 判断一个成功确认能证明什么。

## 第三段 · 同一轨迹如何复现

7. [[26_tim_causal_chain_analysis|训推偏差]] 找出同一策略下仍可能改变分数的计算环节。
8. [[17_slime_train_inference_consistency_analysis|支持集重放]] 对齐训练重算和推理实际使用的候选词集合。
9. [[33_rollout_logprob_diagnosis_guide|逐词对数概率排查]] 用混合温度与填充行两个对照，判断第一处差异出现在采样前还是采样后。
