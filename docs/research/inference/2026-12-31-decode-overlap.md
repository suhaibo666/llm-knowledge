# 解码关键路径复核 · 怎样拆开少做、早做与并行做

**建议在[关键路径指南 §2–3](../../../wiki/01_theory/05_inference/42_inference_critical_path_guide.md)补一个分阶段对照。** 比较旧实现和最终实现只能得到组合收益。若改动同时删掉重复计算、换执行顺序、引入辅助流，至少需要保留“已去重、仍串行”的中间条件，才能判断重叠的净贡献。下面分别核读不同版本，不能将它们串成一次运行。

## 1. 先找下游最早能读结果的位置

| 机制 | 生产与消费的实际边界 | 必须保留的反例 |
|---|---|---|
| [共享专家并行](https://github.com/sgl-project/sglang/commit/fe900a67e34c89a648d1a448db52cdd2bb7caab7) | [moe_transport.py](https://github.com/sgl-project/sglang/blob/fe900a67e34c89a648d1a448db52cdd2bb7caab7/python/sglang/srt/models/deepseek_common/moe_transport.py#L188-L246) 让辅助流基于本地输入做共享专家，主路返回本地行后经 _join_shared 等待，再相加。保留输入引用直至汇合。 | 注意力张量并行度大于 1、无辅助流或进入部分图捕获路径时不走这条重叠分支。test_local_shared_replay 还检查异常释放与再次进入。只看辅助流变短不能证明加法提前。 |
| [草稿提前回传](https://github.com/sgl-project/sglang/commit/4a6b76714961a6730a99d2a4de00ed1992658cfe) | 流水线末级保留本地结果时，_pp_make_local_result 先让复制流等待生产事件，提交复制后记录事件。[消费处](https://github.com/sgl-project/sglang/blob/4a6b76714961a6730a99d2a4de00ed1992658cfe/python/sglang/srt/managers/scheduler_pp_mixin.py#L363-L398)处理结果前仍须同步。 | test_pp_local_result_async_draft_copy 覆盖仅含分块请求、混合请求与关闭开关。若消费端立即等待或根本没有草稿复制，不能按整段复制时长记收益。 |
| [解码行重排](https://github.com/sgl-project/sglang/commit/814d04f2be9a7ab45f93ef62596cda8022ff748b) | 在指定后端与设备上按缓存长度稳定降序，所有行字段都要随请求移动。test_reorder_keeps_every_row_with_its_request 与 test_overlap_relay_follows_the_reordered_rows 验证相邻步骤的行关联。 | 双批重叠与 HiSparse 关闭这一优化。应把排序成本计入主机侧时长，不能将行序变化解释为准入提前。 |
| [混合批分两次调用](https://github.com/vllm-project/vllm/commit/8a24dabe22883c1640cc81b5e1f8a55b7b558cbf) | FlashAttention 2 让前部单词元解码采用独立查询长度，其余请求重新定位起点。调度批仍是一个，发射数会变化。 | 不含预填充或不含解码的批次不会从拆分中受益。需保持有效词元和行映射相同，检查额外发射是否落到关键路径。 |
| [异构写入](https://github.com/vllm-project/vllm/commit/876053251e7975543fc3351feb03ab3f447cf9b9) | MoRIIO 的流水预填充阶段可能只有对端块行的一部分，使用对端通告的跨度。对照 test_block_outer_stage_writes_into_a_longer_peer_block_row。 | 物理块 0 的起始偏移为零，不能检出跨度错误。先验证非零块和目标布局，再比较耗时。 |
| [短上下文解码图](https://github.com/sgl-project/sglang/blob/10061912349e8b6d2be241e81cb65e6826ff0bd2/python/sglang/srt/layers/attention/flashinfer_backend.py#L478-L495) | max_kv_len 由请求池的 row_width 决定。新增条件要求张量核心路径和池行宽不超过 128。解码图元数据更新把禁用拆分标志传给后端。 | 同样运行 100 个历史词元，行宽 128 和 256 在普通张量核心模式下对新条件分别为真、假。确定性模式另行强制禁用，不应混作反例。 |

## 2. 用一个反事实检查收益归属

固定一次解码步的输入、专家选择、有效行、硬件和拓扑，忽略未列出的工作。以下毫秒数均为教学设定，假定无其他资源竞争，汇合后的固定工作耗时 1 毫秒。重复工作为独立可移除的额外 2 毫秒，不能从上述源码推断其实际耗时。

| 条件 | 改动 | 计算 | 结束时刻 |
|---|---|---|---:|
| A | 旧串行路径 | 额外 2 + 主路 6 + 共享 4 + 收尾 1 | 13 |
| B | 只去重 | 主路 6 + 共享 4 + 收尾 1 | 11 |
| C | 去重后允许并行 | 两路最晚在第 6 毫秒完成，暴露的汇合开销 0.5，收尾 1 | 7.5 |
| D | C 的争用反例 | 带宽争用把主路拉长至 10，汇合 0.5，收尾 1 | 11.5 |

A 到 C 一共省 5.5 毫秒，去重贡献 2 毫秒，沿此顺序并行净省 3.5 毫秒。D 仍快于 A，却比 B 慢 0.5 毫秒。只报组合收益会掩盖“关闭重叠更快”的结论。汇合开销只计最晚分支之后额外暴露的部分，等待较慢分支的时间已经包含在两路最大值中。

## 3. 下一次验收

- 先检查共享项只加一次、行映射和结果快照不变、目标块可读。涉及精度差异先保存失败用例并停止性能采纳。
- 保留主机发射、设备就绪、最后一个消费者和跨卡最晚完成事件。固定负载做逐项比较，报告正式无探针结果与波动。若分支不能独立切换，只报告联合差值，注明哪些贡献仍不可辨。
- 建议回归题沿用 X07，增加“同一条请求为何因池行宽走不同路径”和“快于旧版却应关闭重叠”的负例。案例只支持条件化推演，未运行上游测试、设备或集群实验。原指南的指标基线保持不变。
