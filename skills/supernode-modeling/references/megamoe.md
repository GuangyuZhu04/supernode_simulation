# Ascend MegaMoE 性能仿真

[训练算子](training-operators.md) · [多流与跨卡调度](training-execution.md) · [单次调用示例](../../../examples/training_megamoe.yaml)

先判断用户要的是本地专家矩阵服务、一次融合调用，还是训练图中的实际暴露。只有 `kernel.kind: megamoe` 时只能估计本地专家工作。单次融合调用和整步都使用训练 DAG 求解器，逐事件竞争端口、HBM、L2、AIC 和 AIV。

## 单算子

在仓库根目录运行以下示例。默认 L4，指定 `--levels L0 L1 L2 L3 L4` 可按级别检查。L0 只有资源下界。

~~~powershell
$tool = "skills/supernode-modeling/scripts/run_training_dag.py"
$study = "examples/training_dag_precision.yaml"
$call = "examples/training_megamoe.yaml"
python $tool $study --megamoe $call --megamoe-reference -o outputs/moe-before
python $tool $study --megamoe $call -o outputs/moe-after
~~~

示例为合成负载，不能当作盘古的性能数据。两次使用相同的专家行数、有效载荷、分块和 Scatter 方式。对照使用原列块、SDMA，省略融合核内的 AICPU 描述符。新路径请求面板复用、AICPU 调度和 AIV 搬运。小矩阵可能无法配对，或由通信主导。新路径不保证预测时间更短。

| 输入 | 含义 |
|---|---|
| `study` | 含 Ascend、计算、网络、模型、并行度和 `operator_model` 的资源清单。不能传已拟合倍率、实测规则、CA 窗口或算子启动时长。 |
| `model`、`cards`、`rank`、`ep_group` | 对应清单中的模型键、参与卡数、本卡和 EP 组有序成员。组长与清单中的 EP 大小一致。 |
| `tokens`、`expert_rows` | 本卡 token 数和本地每个路由专家实际行数。可有空专家。当前单算子按收发平衡建模，行数之和须为 tokens × top_k，列表长度为总专家数除以 EP 大小。逐源不均衡交换用整图 `--workload` 或显式物理矩阵。 |
| `hidden`、`intermediate`、`shared_experts` | 可选的结构覆盖，省略时沿用模型。当前用共享专家作为一次融合调用的入口，纯路由调用须另外提供真实依赖图。 |
| `phase`、`shared_dtype`、`routed_dtype` | 一次只算 forward 或 backward。默认共享 BF16、路由 FP8。将 W8A8 近似为 FP8 吞吐时，说明该精度代理和真实实现的差异。 |
| `dispatch_bytes`、`combine_bytes` | 每次调用各自的本卡对外发送总有效载荷（B）。排除本地自发、接收和协议头。不能再乘 EP 卡数或块数。反向先运行 Combine 反传再运行 Dispatch 反传，按相应方向给出梯度载荷。 |
| `chunks` | 每个方向的块数。整数载荷近等分，余数字节给最早的块。共享专家工作仅一份，整组路由工作按块分摊，权重读取和补齐不能逐块重新算一遍。 |
| `control` | 结构假设或已有硬件资料给出的 `clock_hz`、`cycles_per_command`、`engines`。就绪的路由块与两个方向的 EP 块各用一条描述符，不按 Scalar 逐块重新下发。 |
| `scatter` | 默认 `materialized`。有实现依据时对照 `direct`，只省去额外的 BF16 中间张量读写，保留行索引、AIV 运算、EP 及其载荷。 |

### 执行和计时

- AICPU 在原依赖满足后调度各块。分发和共享专家计算可以并发，路由块等待相应的输入，合并等待该块输出。命令服务、排队、MTE 搬运和网络传输使用同一时间线。AIV 的收发需求按 UB 读写端口速度和参与核数推导。
- AIC 在前向或重算尝试复用相邻两个 N 方向的输入面板。只有列可整分、不会增加波次成本，且 L0、L1、L2 容量允许时才配对。不改普通 GEMM 或专家 dX、dW 的分块。
- 单算子清单没有外部 HCCL，也不含完整的路由打分、权重预取、量化和训练框架等待。用 `preset.json` 中的 `calls.<级别>.scatter_ms` 和 `with_scatter_ms` 查核外 Scatter 与包含 Scatter 的总时间。用 `L4/megamoe.csv` 对比融合核。不能把隔离窗口再加到已包含同一批专家和 EP 事件的整步中。

## 已有训练图

使用 `--graph` 时按已有 DAG 的依赖和负载执行。普通图不传预设即可保留原预测。使用 `--preset ascend-moe` 会对含 MegaMoE 的 Ascend 图请求前向面板复用，保留既有 Scatter 和网络。未指定 `board.streaming_parts` 时，仅自动选择方向可判断、无手工字节覆盖且名称无歧义的转置与量化。已知的向量搬运可按实际名称声明 `streaming_parts`。默认 `program` 只在同一部件内重叠读写，计入首块填充与最后一块排空。单波或单向搬运不获此收益。

~~~powershell
python $tool $study --graph examples/training_dag_synthetic.yaml --schedule examples/training_dag_schedule.yaml --ports examples/training_dag_ports.yaml --preset ascend-moe -o outputs/moe-dag
~~~

**不能从操作数猜调度器。** 通用预设只有在调度清单明确列出 `moe_dispatch` 时才启用内部控制器。按图中实际的入口和路由块 `op` 配置，每个迭代、阶段和层只允许一个入口。下面片段使用盘古历史图中的操作名。已有外部 HCCL 时保留原 `control.rules`，只有内部 EP 时才允许空规则。已知路径为 SDMA 时保留原路径，不要强行改用该预设。

~~~yaml
moe_dispatch:
  entry_op: 共享专家
  routed_ops: [路由专家]
board:
  ep: {path: mte}
  streaming_scope: program
  streaming_parts: [TensorMove, Transpose, DynamicBlockMxQuant]
~~~

### 盘古 200B-VL

仅在仓库中使用原 V3 matched 数据目录，包括 `study.json`、`graph.json.gz`、`ports.json` 和 `schedule.json`。适用于 DP64、CP4、EP32、四微批、256 卡。若技能已复制，可用环境变量 `SUPERNODE_SIM_ROOT` 指向配套仓库。对非 CP4 任务另建训练图，不套历史图的拓扑。

~~~powershell
$base = "outputs/pangu-schedule-v3/matched/selected/L4"
python $tool $base --preset pangu-cp4 -o outputs/pangu-operators
python $tool $base --preset pangu-cp4-vision -o outputs/pangu-vision
python $tool $base --preset pangu-cp4-physical -o outputs/pangu-physical
~~~

| 使用目的 | 首选方案 | 边界 |
|---|---|---|
| 专家算子、计算偏差 | `pangu-cp4` | 同部件读写流水、AICPU、AIV、配对面板，保留原网络。 |
| 算子和同类通信共同评分 | `pangu-cp4-vision` | 增加 24 层视觉梯度就绪和 28 个物理通信窗口。假设规则组网和递归集合算法。 |
| 核对整步暴露和交接 | `pangu-cp4-physical` | 再增加 12 个词表 AG、8 个词表 RS 物理窗口。暴露改善，但稠密通信总窗口可能偏长。 |

这三组都保留独立 Scatter 暂存。前向准确度在两份历史样本中改善，反向偏差有所增加。不要按实测时长挑选分块、拓扑或控制器倍率。见[验证方法](../../../docs/training-fidelity/pangu-compute-v4.md)。V3 基线是相同四个文件按默认详细机制运行，不能用 `--baseline` 代替。

## 读取与复跑

1. 打开 `summary.json` 和 `L4/megamoe.csv`，按 rank、iteration、phase、layer、direction 对齐。一行代表这些字段中的同组事件。只有 `scope=fused` 同时包含纯专家计算节点与内部 EP。混合配方不能可靠拆分时排除该计算节点。只有单一类别时检查 `compute_only` 或 `ep_only`，不要误报整核时延。
2. `fused_ms = compute_ms + ep_ms − overlap_ms`。`ep_only_ms = ep_ms − overlap_ms`。`ep_hidden_pct` 用核内交集除以 EP 并集，不能用外部通信交集 `hccl_overlap_ms` 代替。跨调用汇总须先确认调用窗口之间互不交叠。没有 EP 时隐藏率留空。
3. `span_ms` 包含首末之间的空档，`gap_ms` 是空档时长。AICPU 命令、服务与排队时间已经计入对应活动窗口，不单独追加。专家 L2 读写按分块份额计算，EP 读写单列。用 `paired` 检查是否实际配对。普通事件 CSV 用秒，MegaMoE 字段用毫秒，Trace 用微秒。
4. 使用 `L4/study.json`、`graph.resolved.json.gz`、`schedule.resolved.json` 和导出的 `ports.resolved.json`（如有）复跑时不再传预设。只有实测整核边界的情况下，核内分段和重叠率必须标为模型推导。

<!-- provenance: supernode-modeling/v1/0621b03f66795a7996e858d21a36b5d2 -->
