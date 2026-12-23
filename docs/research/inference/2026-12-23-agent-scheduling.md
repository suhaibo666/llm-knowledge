# AgentRL 调度专项 · 预取、排序与准入能否共用一个优先级

**结论**：不能直接共用。下一次工具返回的时间、整条轨迹剩余的工作和训练端剩余的版本预算是三个量。原来的工具预取候选只有一篇论文，现补入轨迹调度论文和两套独立的实现证据。保留 agent-return 标识。用户指定建设本专项，按现有后训练框架方法段收录，不扩建框架目录。

## 三个会改变决策的差别

| 判断 | 证据与定位 | 容易犯的错误 |
|---|---|---|
| 何时恢复下一轮所需的键值缓存 | [MIA v1](https://arxiv.org/pdf/2612.33167v1) §3.3 的式 3、§3.4。总等待分布要以“到现在仍未返回”为条件，再和恢复成本及驻留状态一起看 | 把工具时长提示的上界当硬截止，或把所有历史样本的均值当剩余等待 |
| 多条轨迹竞争执行槽时谁先跑 | [Heddle v1](https://arxiv.org/pdf/2603.28101v1) §4、图 9、算法 1。用逐轮上下文更新长度预测，考虑长轨迹的多次排队惩罚 | 把预测总长当成即将返回的概率。长轨迹优先也不保证最早交付指定训练组 |
| 还能接收多少新样本 | [AReaL 准入](https://github.com/areal-project/AReaL/blob/b23fa6cf9c8edfebcf055079ab78913128bc4579/areal/infra/staleness_manager.py) 的 get_capacity，以及 [verl 工具汇集](https://github.com/verl-project/verl/blob/254a23edc62f25ebfae626e3932ae285d6f86009/verl/experimental/agent_loop/tool_agent_loop.py) 的 _handle_processing_tools_state | 看到空卡就扩大发送，或把工具返回重复计为新增轨迹 |

这不是同一系统的调用栈。MIA 面向智能体服务，未证明强化学习训练收益。Heddle 的轨迹调度也不能代替训练算法的组门槛。另读 [verl 普通批入口](https://github.com/verl-project/verl/blob/254a23edc62f25ebfae626e3932ae285d6f86009/verl/experimental/agent_loop/agent_loop.py) 的两层汇集，作为分清工具、轨迹与批次的交叉检查。

## 验收与后续

[正文](../../../wiki/02_engineering/04_posttrain_frameworks/34_agent_rl_scheduling_guide.md)与[导读](../../../wiki/courses/agent_rl_scheduling.md)分别承担决策推演和阅读依赖。用 R13–R15 检查返回预测失准、并行工具等待与版本准入。教学对照中 G4 迟到时，提前预取对 G 的交付收益消失。下一步优先查真实工具队列、奖励并发与组截断导致的选择偏差。未运行设备、训练任务或外部工具负载。
