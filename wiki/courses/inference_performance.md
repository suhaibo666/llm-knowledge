---
title: "推理性能优化：测量、定位、优化与验收"
---

# 推理性能优化：测量、定位、优化与验收

## 所有场景先读

1. [[40_inference_benchmarking_guide|性能评测]] 固定输入输出分布、到达方式、质量条件和达标分母。
2. [[42_inference_critical_path_guide|关键路径分析]] 从时间线推演哪些局部收益能传到请求完成点。
3. [[11_inference_cost_model_analysis|成本上界]] 估算算力、带宽与显存约束，再选下面最相符的一条路径。

## 首词慢，或长请求拖慢其他请求

4. [[15_continuous_batching_analysis|连续批处理]] 区分排队、请求名额与缓存容量。
5. [[16_chunked_prefill_analysis|长输入分块]] 比较首词等待与正在生成的请求停顿。
6. [[14_prefix_caching_analysis|前缀缓存]] 验证命中能否真的减少计算。
7. [[26_prefill_decode_disaggregation_analysis|预填充与解码分离]] 检查两个池和链路谁先饱和。

## 解码慢，或并发升高后单步变长

8. [[35_inference_execution_optimization_analysis|执行开销]] 定位发射、融合、图复用和填充带来的变化。
9. [[21_kv_compression_analysis|长上下文状态]] 比较压缩收益与数据读取、还原和质量代价。
10. [[23_speculative_decoding_analysis|投机解码]] 把一轮成本换算成每个有效提交词元的成本。
11. [[31_moe_inference_analysis|混合专家推理]] 沿路由、跨卡传输与负载差异追查慢卡。
12. [[30_inference_parallelism_composition_analysis|并行组合]] 核对切分、同步与通信路径的成本。

## 证据指向设备时选读

13. [[11_operator_optimization_guide|算子优化]] 把访存、占用与计算假设落到可观测事件。
14. [[22_ascend_kernel_execution_model_analysis|昇腾执行模型]] 识别搬运、计算和同步之间的依赖。
15. [[10_cuda_execution_model_guide|CUDA 执行模型]] 核对线程组织、内存访问和执行并发。

## 回到服务验收

16. [[23_vllm_observability_reliability_analysis|请求与执行指标]] 将设备证据接回服务侧时间点。
17. [[04_vllm_performance_tuning_guide|vLLM 单变量实验]] 固定负载并制定回滚条件。
18. [[41_inference_optimization_guide|优化组合]] 逐项核对正确性、服务目标、资源与成本，再决定是否采用。
