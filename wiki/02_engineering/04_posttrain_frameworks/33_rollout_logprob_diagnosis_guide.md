---
title: "RL rollout 的逐词对数概率为什么对不上"
---

# RL rollout 的逐词对数概率为什么对不上

> **源码基线**：`verl-project/verl@eb5e6920883b9936ad2eaacc03b95feb47e3ab5d`（2026-12-22，训练侧样例）
> **源码基线**：`vllm-project/vllm@1962218ab44de15dace87130f2fe6274eec0ed51`（2026-12-22，量化样例）
> **主题**：强化学习（RL）中，把生成轨迹（rollout）记录的逐词对数概率与训练端重算值对齐。用两个独立源码案例区分采样后处理偏差和前向数值偏差。
> **适用范围**：比较同一行为策略、同一前缀下同一输出词元的结果。两个提交分别核读，不推定属于同一部署。没有运行上游设备测试。
> **最近更新**：2026-12-23。

## 1. 先锁定第一处差异

假设训练开始前就发现某条回答的第 37 个输出词元对不上。先找出两边为它打分的那一行，确认前 36 个输出词元和原始提示都相同。若比较的是两次重新采样得到的不同前缀，后续分数已经在回答不同问题。此时追查第 37 个位置的浮点误差，无法解释两条轨迹在哪里分开。

保留一次采样的请求标识、词元序列、有效响应掩码、逐段权重版本、采样参数与原始分数（logits）。重放时固定这条轨迹，不重新抽样。只比较参与损失计算的位置，先检查形状、位置偏移和非有限值，再报告首个不同位置、不同位置数和最大绝对差。若要求逐位相同，还要在相同数据类型下核对原始位模式。平均差为零可能仅仅是两个位置的误差相互抵消。

| 观察到的第一个分歧 | 下一步只改变什么 | 什么结果会推翻当前判断 |
|---|---|---|
| 权重标签相同，但一段轨迹经历过续生成 | 按分段版本和前缀恢复，隔离旧缓存 | 已证明实际权重和缓存都一致，分歧仍存在 |
| 原始分数一致，所选词元的对数概率不同 | 让两侧消费同一份分数和标签，逐个对齐截断、温度及计算路径 | 对齐后处理后仍不同，先核对标签索引和记录口径 |
| 采样前分数已经不同 | 保持有效行和布局不变，只改填充内容，检查第一处共享缩放值 | 缩放值及量化后的有效行均未变，应继续向前定位 |

这里的“一致”需要先声明比较对象。异步训练用更新后的策略给旧样本打分，本来就可能得到新概率。先按 [[25_on_policy_off_policy_staleness_analysis|行为策略与训练策略]] 分开记录，再判断哪些值应当复现。

## 2. 同一份分数，为什么分块边界也要记录

在 verl 的全分片数据并行（FSDP）训练路径里，`batch_invariant=True` 时，`logprobs_from_logits` 把行按每块 2048 行分开处理。对图形处理器（GPU）上的每一块，`_sampler_chunk_logprobs` 先把小于 `1e-5` 的温度按 1 处理。整块都是 1 时不传温度；否则这一块走带温度的路径。

设同一行原始分数采用 BF16（16 位脑浮点格式），该行温度为 1。构造两个只改变邻居温度的对照。

| 目标行所在块 | 进入概率内核前的处理 | 能从源码推出什么 |
|---|---|---|
| 所有行温度都是 1 | 沿用输入数据类型 | 目标行以 BF16 输入 |
| 同一块另有一行温度为 0.7 | 整块复制为 FP32（32 位浮点），再调用温度内核 | 目标行也经过 FP32 路径 |
| 温度 0.7 的行落在下一块，本块其余温度都是 1 | 本块独立判断 | 目标行恢复第一条路径 |

**输入路径变了，不能断言一定出现位差。** 上述对照给出了一个可证伪的原因。采集目标行实际进入的内核、数据类型和结果，把相同输入送到两边。若差异随块边界移动，再核查训练分块和采样批次是否作出了相同选择。

还有一个更早的分叉。若采样端记录经过 top-k 或 top-p 截断后重新归一化的概率，训练端在完整词表上归一化，哪怕同一词元在两边都保留，分母也可能不同。该提交的确定性说明要求相关对照使用 `rollout.top_k=-1`、`rollout.top_p=1`，同批采用相同温度，并排除自行计算概率的融合路径。完整支持集的重放问题见 [[17_slime_train_inference_consistency_analysis|slime 训推一致性]]，具体配置不可跨框架照搬。

## 3. 原始分数已变，先检查填充行有没有参与缩放

另一个独立案例来自 vLLM。计算图为了复用固定形状而引入填充行。若八位浮点（FP8）动态量化让整个张量共用一个缩放因子，最终丢弃填充行的输出也来不及消除它们对最大值的影响。

上游测试构造 8 行、每行 1024 个元素的输入。前 3 行为正无穷，标为填充，其余全为 1。`QuantFP8._padding_masked_scale` 先求每行绝对值的最大值，再把填充行的最大值置零，最后跨行取最大值。此时有效峰值是 1。若把掩码操作挪到全局归约之后，峰值已经被无穷大污染。

第二次调用只传原张量的第 3 至 5 行（从零编号）。原掩码仍有 8 行，不能用于这 3 行。该实现遇到长度不符时退出掩码分支，走常规缩放路径。两个输入都应得到同一个缩放值，理由不同。这个反例只针对动态逐张量缩放，不能直接外推到逐行缩放、固定缩放或其他设备实现。

## 4. 哪些证据足以结束排查

- 若原始分数完全相同，先检查第 2 节。上游前向测试用 `torch.equal` 比较数值，反向梯度用带容差的 `assert_close`。两项结论不能互换。测试中每次把整批设成同一温度，不能据此确认混合温度场景。
- 若原始分数已变，第 3 节的对照只能定位一处可能的偏差。修复后还要重放原始轨迹，比较所有有效位置。只验证一个缩放值不足以验收完整训练链路。
- 若只有跨权重发布的轨迹出现分歧，回到 [[25_vllm_weight_transfer_online_update_analysis#5.1 KV、prefix、multimodal 与 encoder cache|权重切换与缓存边界]]，先核对实际版本和旧写入是否排空，再考虑数值路径。

## 5. 源码与测试复核入口

| 案例 | 实现及反例 |
|---|---|
| verl | [torch_functional.py](https://github.com/verl-project/verl/blob/eb5e6920883b9936ad2eaacc03b95feb47e3ab5d/verl/utils/tensor/torch_functional.py) 中的 `logprobs_from_logits`、`_sampler_chunk_logprobs`、`_SamplerV2LogProbs.forward/backward`，配合[确定性说明](https://github.com/verl-project/verl/blob/eb5e6920883b9936ad2eaacc03b95feb47e3ab5d/docs/advance/determinism.md) 与[单温度前向和梯度测试](https://github.com/verl-project/verl/blob/eb5e6920883b9936ad2eaacc03b95feb47e3ab5d/tests/utils/test_logprobs_from_logits_batch_invariant_on_gpu.py)阅读。 |
| vLLM | [input_quant_fp8.py](https://github.com/vllm-project/vllm/blob/1962218ab44de15dace87130f2fe6274eec0ed51/vllm/model_executor/layers/quantization/input_quant_fp8.py) 中的 `QuantFP8.forward_cuda`、`forward_native` 和 `_padding_masked_scale`，与 [test_quantfp8_per_tensor_ignores_padding_rows](https://github.com/vllm-project/vllm/blob/1962218ab44de15dace87130f2fe6274eec0ed51/tests/kernels/quantization/test_fp8_quant.py) 的完整张量与切片对照。 |

## Related Pages

- [[courses/rollout_consistency|RL rollout 一致性阅读路线]] 从策略身份一路查到逐词复现。
- [[26_tim_causal_chain_analysis|训推偏差的因果链]] 解释微小数值差如何影响训练。
- [[20_batch_invariance_guide|批次不变性]] 讨论算子层面哪些计算会受同批其他请求影响。
- [[19_inference_quantization_analysis|推理量化基础]] 解释缩放粒度和误差来源。
