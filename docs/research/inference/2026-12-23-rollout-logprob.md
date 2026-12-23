# 首个自主专题的立项与核证

12 月 22 日和 23 日共九条候选，按能改变的技术判断归为五组。[筛选记录](topics.json)保存四项评分和反例。[今日来源](../../radar/inference/2026-12-23.md)中的 verl/9208 与 vllm/65820 分别在采样后处理与前向量化处改变排查顺序，能够用同一份轨迹分层定位。优先建设这个诊断专题。其余方向保留各自条件，不合并为一篇行业综述。

| 方向 | 分数 | 本轮处置 |
|---|---:|---|
| 从训练与采样的首个分歧定位逐词概率偏差 | 8 | 新建跨框架排查指南，配一条九步导读和两题 |
| 多版本轨迹与共享权重快照 | 7 | 优先查证分片间的可见性。两篇论文尚未闭合共同假设 |
| 长上下文迁移与低位压缩 | 6 | 先统一质量和成本口径，考虑补已有页 |
| 工具返回时间与缓存预取 | 5 | 等待另一种负载或独立证据 |
| 缓存布局与磁盘写入 | 4 | 分开跟踪，避免把共享关键词当作共同根因 |

## 为什么需要新页

原有理论 25、26 解释版本和偏差，slime 17 解释支持集与重放，vLLM 25 说明状态边界。它们没有给出“第一处差异是在 logits 之前还是之后”的跨实现诊断顺序。新页只承担这项排查任务。日后同一问题有新版本时先更新这页；算法理论、框架全貌与缓存协议不迁移。

## 关键证据和反例

- [verl 的实现](https://github.com/verl-project/verl/blob/eb5e6920883b9936ad2eaacc03b95feb47e3ab5d/verl/utils/tensor/torch_functional.py)和[设备测试](https://github.com/verl-project/verl/blob/eb5e6920883b9936ad2eaacc03b95feb47e3ab5d/tests/utils/test_logprobs_from_logits_batch_invariant_on_gpu.py)分别核对了行分块和单温度断言。混温度跨块的结果是源码推演，未作为实测。
- [vLLM 的缩放函数](https://github.com/vllm-project/vllm/blob/1962218ab44de15dace87130f2fe6274eec0ed51/vllm/model_executor/layers/quantization/input_quant_fp8.py)和[掩码测试](https://github.com/vllm-project/vllm/blob/1962218ab44de15dace87130f2fe6274eec0ed51/tests/kernels/quantization/test_fp8_quant.py)对照了完整输入与不匹配切片。该测试不保证端到端逐位相等。

两个版本通过 GitHub 定点读取，未替换各域固定提交，未跑 GPU 设备测试。检索与回归入口为 [R11、R12](../../evaluations/questions.md)，读者入口为[导读](../../../wiki/courses/rollout_consistency.md)与[诊断页](../../../wiki/02_engineering/04_posttrain_frameworks/33_rollout_logprob_diagnosis_guide.md)。
