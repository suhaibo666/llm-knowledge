# 续生成后，投机解码的接受率代表哪一段工作？

**结论**　verl 这条训练器路径先按逻辑响应合并后端已报告的分段计数，再逐响应算比例并等权平均。日志有值只能确认满足了该批的字段检查，不能证明每个被中断的后端请求都报告了统计。建议补入[推理评测方法 §3](../../../wiki/01_theory/05_inference/40_inference_benchmarking_guide.md)，与[训练消费](../../../wiki/02_engineering/04_posttrain_frameworks/34_agent_rl_scheduling_guide.md)交叉验证。

## 单一提交的完整路径

[原始候选](../../radar/inference/2026-12-31.md)来自 verl 566cf7203542268dc84f4fd1c47cba2da52cca27。以下均按这份树静态核对，不将它替换为库内 verl 全域基线。

1. [vLLM 适配层](https://github.com/verl-project/verl/blob/566cf7203542268dc84f4fd1c47cba2da52cca27/verl/workers/rollout/vllm/vllm_async_server.py#L954-L965)从 summary 取草稿词数、接受的草稿词数和验证步数。中断段没有统计时不触发同一缺失告警。
2. [逻辑响应拼接](https://github.com/verl-project/verl/blob/566cf7203542268dc84f4fd1c47cba2da52cca27/verl/workers/rollout/llm_server.py#L414-L423)逐字段累加非空值。[续生成测试](https://github.com/verl-project/verl/blob/566cf7203542268dc84f4fd1c47cba2da52cca27/tests/workers/rollout/test_llm_server_routed_experts_on_cpu.py#L97-L108)提供三个片段，首段未上报，另两段各报 (3,1,1)。期望结果为 (6,2,2)。首段在该测试中没有输出词元，测试没有证明现实中未报段从未做过草稿计算。
3. [PPOTrainer._fetch_metric_data](https://github.com/verl-project/verl/blob/566cf7203542268dc84f4fd1c47cba2da52cca27/verl/trainer/ppo/v1/trainer_base.py#L2144-L2161)检查 rollout 的多词元预测开关。只有所有 extra_fields 都包含草稿计数键，才读入三列，否则保持三列为空。这里只预检草稿键，另外两个键缺失可能在取值时报错，不能依赖它自动补零。
4. [compute_spec_decode_metrics](https://github.com/verl-project/verl/blob/566cf7203542268dc84f4fd1c47cba2da52cca27/verl/trainer/ppo/trainer_utils.py#L105-L151)收到三列全空直接返回空字典。可选掩码先去掉填充响应。记三个计数为 D、A、V。每条的接受率为 A/D，接受长度为 1+A/V。相应分母为零时该项按零纳入均值；掩码去掉所有行时不产出指标。

## 独立检查生产端的零步语义

对照 vLLM 3a5cc38a7b0b9ef7c17dc670ca186c3c651c1373，未验证两个版本在同一环境配套运行。

- [调度器](https://github.com/vllm-project/vllm/blob/3a5cc38a7b0b9ef7c17dc670ca186c3c651c1373/vllm/v1/core/sched/scheduler.py#L3580-L3581)在启用请求统计后初始化空列表。[take_spec_decode_stats](https://github.com/vllm-project/vllm/blob/3a5cc38a7b0b9ef7c17dc670ca186c3c651c1373/vllm/v1/request.py)区分未启用和已启用但列表为空。后者仍能构造统计对象。[输出处理](https://github.com/vllm-project/vllm/blob/3a5cc38a7b0b9ef7c17dc670ca186c3c651c1373/vllm/v1/engine/output_processor.py#L895-L905)先创建累积器，再逐步处理三元组。即使这一批没有验证步，也有可能拿到对象。
- [RequestSpecDecodeMetrics.to_dict](https://github.com/vllm-project/vllm/blob/3a5cc38a7b0b9ef7c17dc670ca186c3c651c1373/vllm/v1/metrics/stats.py#L366-L446)从直方图的计数和得到验证步数，从按接受个数加权的和得到已接受草稿数。提议数还包含语法无效的草稿，和实际经过目标模型前向的草稿数分列。verl 上述路径取的是提议数，不能从接收的三列恢复验证过的草稿总数。
- 若明确收到 (0,0,0)，该版 vLLM 报接受率 0、平均接受长度 **1**，verl 根据计数重算得到 **0** 和 **0**。这两个值是零步约定，不能解释为实际推进了一词或完全没有生成。若根本没有对象，还需单独检查批次是否产出日志。

## 两个反例

| 响应 | D | A | V | 接受率 | 接受长度 |
|---|---:|---:|---:|---:|---:|
| 短 | 1 | 1 | 1 | 100% | 2 |
| 长 | 9 | 1 | 3 | 11.11% | 1.3333 |

响应等权时为 55.56% 和 1.6667。按所有草稿汇总为 2/10，即 20%，按验证步汇总为 1+2/4，即 1.5。前者回答一条典型响应的平均值，后者更接近每个草稿或验证步的产出。若再加入一条未被掩码去掉、三个计数均为零的真实响应，前者变成 37.04% 和 1.1111，汇总比率保持不变。

再看一个只有一次续生成的请求。最后一段报 (3,3,1)，前段已中断且没有统计。若前段完全没发草稿，完整接受率为 100%；若前段实际发了 9 个且全被拒绝，完整接受率只有 25%。两种世界的日志完全一样。必须另存应报告段数、实际报告段数、终止原因以及未报告工作量的可用界限。仅凭段数覆盖率也无法恢复全量分母。

## 维护判据

在 T40 用这两个反例补足缺失、零值、填充和分母的区别。与 R08、R10 联动，冻结权重、采样参数、任务分布和中断策略，按同一时间窗记录草稿与验证耗时、组最晚完成、奖励有效、消费时版本准入和实际训练组数。若接受率升高而有效组吞吐下降，优先排查长尾和验证代价。此处只核读代码与测试并复算算例，未复跑上游或设备实验。
