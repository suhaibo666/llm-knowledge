# V05 · 流水并行的检索遗漏

**处置为 closed。** 现有 [vLLM 分布式推理 §5.2、§7.1](../../../wiki/02_engineering/03_infer_frameworks/vllm/18_vllm_distributed_inference_analysis.md) 覆盖了采样结果回传与配置限制。没有发现需要改写正文的证据。改动仅涉及本地检索词表、短语识别与回归测试。

## 证据与反例

固定 vllm-project/vllm@199cb9b964822e59ab9b58d88e7be31eb419a2ae。通过 git show 静态核验，无源码切换。

- [第二代执行器](https://github.com/vllm-project/vllm/blob/199cb9b964822e59ab9b58d88e7be31eb419a2ae/vllm/v1/worker/gpu/model_runner.py) 在流水并行（PP）级数超过一时构造 PPHandler。非末级调用 receive，末级采样后广播采样结果、采样数和拒绝数。
- [配置检查](https://github.com/vllm-project/vllm/blob/199cb9b964822e59ab9b58d88e7be31eb419a2ae/vllm/config/vllm.py) 只在 use_ubatching 为真时调用 _get_dbo_unsupported_features。双批重叠（DBO）与流水并行的组合受限，不能据此推出执行器整体不支持流水并行。
- 另核对[上游集成测试](https://github.com/vllm-project/vllm/blob/199cb9b964822e59ab9b58d88e7be31eb419a2ae/tests/v1/distributed/test_pp_dp_v2.py)中两级流水、两路数据并行、单路张量并行的低并发与中并发用例。需要四张 CUDA 设备，本次只读测试，未执行。

## 检索对照

本地 136 页语料，知识库提交 90716b5 加既有工作区。保持正文、标题、章节排名权重和八页预算不变。旧词表将“流水并行”与宽泛的 pipeline 相连，漏掉 PP 和“流水线并行”。新规则增加两种写法，英文只把完整的 pipeline parallel 或 pipeline parallelism 视作同义词。单独出现 data pipeline 不触发扩展。

| 查询 | 目标页原名次 | 新名次 |
|---|---:|---:|
| V05 原题 | 10 | 6 |
| 开启流水线并行时，第二代执行器怎样拿到末级采样结果？ | 2 | 2 |
| Can the vLLM V2 model runner use pipeline parallelism? | 11 | 6 |
| PP 和双批重叠能在同一配置里使用吗？ | 2 | 3 |

最后一条退后一位但仍在预算内。融合检索找齐指定页的题数从 54/61 到 55/61，普通正文排名仍为 45/61。结果属于同语料回归，没有度量独立读者答对率。命令行检索与站点搜索分开。若新加入的并行资料再次挤出目标页，复查相同问题及变体的召回率和误匹配。
