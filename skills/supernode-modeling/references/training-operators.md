# 分级训练的形状、融合算子与整步反馈

适用于 `training-fidelity` 的均衡整步估算、单个真实形状的服务诊断，以及 L4 多卡窗口与整步的联合分析。以下配置和时长均为合成示例。已有清单省略 `operator_model` 就沿用原有同构探针，窗口不声明 `step_feedback` 就只生成独立回放。

## 快速复跑

在仓库根目录，用项目的 Python 3.11+ 解释器运行。

```powershell
python -m supernode_sim training-fidelity examples/training_fidelity_operators.yaml --l4-replay examples/l4_replay_operators.yaml -o outputs/typed-training
```

[训练清单](../../../examples/training_fidelity_operators.yaml) 演示 FP8 权重、分形状效率、GQA、非均匀专家行数与额外小算子。[多卡清单](../../../examples/l4_replay_operators.yaml) 演示 BF16 投影、打包滑窗注意力、双环预取、晚到卡和组屏障。用 `cases.csv` 和 `operator_trace.html` 看 L0–L4；`kernel_breakdown.csv` 给出本地算子的单次量与每卡调用数。窗口的 `l4_replay/kernels.csv` 是声明的本地形状，`operations.csv` 是加入争用、到达差与同步后的结果。

## 无时长训练图

当模型有多种层、多个微批或相互重叠的通信组时，使用[训练图入口](../scripts/run_training_dag.py)。下面的[资源清单](../../../examples/training_dag_study.yaml)和[无时长图](../../../examples/training_dag_synthetic.yaml)是一段 8 卡合成算例，只含一个块的前反向，不能据此估算整模型工期。先运行同图基线和新版，再按需选择单个机制。

```powershell
$tool = "skills/supernode-modeling/scripts/run_training_dag.py"
$study = "examples/training_dag_study.yaml"
$graph = "examples/training_dag_synthetic.yaml"
python $tool $study --graph $graph --baseline -o outputs/dag-base
python $tool $study --graph $graph -o outputs/dag-detail
python $tool $study --graph $graph --levels L4 --mechanisms buckets ordering protocols -o outputs/dag-network
```

- 训练图支持 YAML、JSON 和 JSON.GZ。资源沿用 `training-fidelity` 清单格式，须显式给出 `operator_model`。计算图拥有实际的层、分组、工作量和位置数。资源清单中的同构模型仅用于原有格式校验。请独立核实容量、损失掩码、数据副本、卡数和分片组，图模式不自动补齐原始轨迹缺失的节点。
- `rank` 是代表卡，`cards` 须出现在资源清单中，`positions` 是所有数据副本的总位置数。`groups` 逐组列出有序 rank，须包含代表卡。连续每 `su_size` 个 rank 一个域。可用 `endpoint_Bps` 指定单向有效注入上限，省略时取两条路径有效带宽之和。单程时延为各自 RTT 的一半。例如标称注入 400 GB/s、两路各 2∶1 时，资源清单中两路分别填 200 GB/s 和 0.8，得到各 160 GB/s，端点 320 GB/s。
- `nodes` 列出 `id/op/phase/layer/stream/recipe/deps`。以依赖表达数据就绪和强制顺序。无依赖的同流操作按就绪时刻执行，同时就绪按 ID 排序。配置 `ordered_after` 可以补充有依据的等待边，如归约队列达到深度后等待最早的一组、微批收尾先排空记忆表再同步词表梯度。不要根据两次开始的实测时间差添加等待。
- `recipes` 为节点复用的算子描述。计算节点给 `parts`，可选更细的替代链 `refined`。每个子项写 `name`、`kernel`，可选 `repeat` 和 `fraction`。详细模式按子项顺序调度算力和 HBM，最后一个子项完成后才释放流和消费者。需要中途发布信号时可用 `signals.after_part`，资源所有权或流发生变化时再拆节点。除矩阵、融合与辅助算子外，`kind: work` 支持指定 `unit: vector|bf16|fp8`、操作数 `operations`、读取和写出字节 `read_bytes/write_bytes`。按通信块分配一次分组专家计算时，各块工作量分数合计应为 1。
- 通信节点写 `kind/group/buckets`。每个桶按**本卡向其他卡发送的有效载荷字节**给出，AllReduce 已含两阶段，广播按每卡平均发送量。片段间按对端数拆分框内外发送量。头部与 Flit 补齐只计入链路，按收发对称估计通信读写 HBM 共两倍载荷。融合核内部 EP 设 `fused: true`，占用网络和 HBM，观察时并入计算。仅给基础图时未指定真实环序、逐卡到达差、跨算子缓存状态和主机空档。详见[联合调度](training-execution.md)。
- 入口拒绝实测时长字段、非零启动覆盖、拟合规则、CA 捕获和校准效率。估计所需的峰值、时钟、协议、队列、内存层级与软件结构仍需说明依据。务必分开保存结构输入、预测和用于评分的测量。不能用聚合预测误差反调倍率。

### 多流与跨卡训练预测

以下沿用手动掩码清单。需要自动等价类、非规则组、逐调用同步、主机队列、真实物理路径、板内分层或动态负载时，先看[训练 DAG 联合调度](training-execution.md)。原来的 `ranks.mask` 对应 `mode: mask`，该限制只适用于手工模式。显式物理拓扑按源发、目的收分别计费。

按以下顺序核对同一训练图。首条建立同图基线，第二条只加调度，第三条再启用逐波 GEMM 和分阶段专家。用相同层级比较。示例的所有负载、通知和控制处理器参数都是合成假设。

```powershell
$tool = "skills/supernode-modeling/scripts/run_training_dag.py"
$graph = "examples/training_dag_synthetic.yaml"
$ports = "examples/training_dag_ports.yaml"
$plan = "examples/training_dag_schedule.yaml"
python $tool examples/training_dag_study.yaml --graph $graph --ports $ports -o outputs/dag-reference
python $tool examples/training_dag_study.yaml --graph $graph --ports $ports --schedule $plan -o outputs/dag-hooks
python $tool examples/training_dag_precision.yaml --graph $graph --ports $ports --schedule $plan -o outputs/dag-precision
```

读取[调度清单](../../../examples/training_dag_schedule.yaml)时按以下字段逐项确认。清单的 `source` 记录依据。每项都可单独省略。L0 检查结构并计算资源下界，代表卡或多类卡口径见 `bound_scope`。L1–L4 同步重新排程。规则 MoE 的 `training-fidelity --mgraph` 使用[另一份同构清单](mgraph.md#逐层跨卡预测)。

| 字段 | 建模与核查 |
|---|---|
| `fifo_streams` | 按图中节点的**提交顺序**添加指定流的 FIFO 边，桶内顺序固定。可用 `['*']` 选择全部流。未指定的流按就绪情况调度。ID 仅为引用和抢占顺序相同情况下的决胜依据。 |
| `signals` | 逐条写 `producer/consumer` 节点 ID，`at: start` 记录开始，`at: end` 记录完成。可指定从 0 开始的 `producer_bucket/consumer_bucket`。默认取生产者第一次启动或最后一次完成，作用于消费者首桶。`notify_cycles` 按计算时钟换算。每条通知与数据依赖、流序共同取最晚就绪时刻。已有硬依赖始终保留。要提前启动预取，应在建图时区分原来的假设触发条件和真实的数据就绪条件。 |
| `ranks` | 在二幂规模的均匀 XOR 布局中，用 `mask` 选择决定工作差异的 rank 位。例如 rank 0、mask 2 表示代表 0、2，mask 3 表示 0、1、2、3。只对 `sync_ops` 中的外部同步集合按每次调用和桶汇合。按 `variants[].rank/replace` 选择同一图里预先声明的替代计算配方，例如相同总 token 下不同的文档分段。每类独占本卡算力、HBM 和有向端口，保留完整组的网络服务。不能据此模拟未知的共享交换机或不对称接线。 |
| `prefetch` | 每个队列给 `name`、可选 `begin_after` 和顺序排列的 `units`。单元的 `gather/consume/release` 分别对应 AG、首消费者、最后使用者。距离 `distance=0` 等前一单元释放，正值在提前相应单元的首次消费开始时触发。队首可在 `begin_after` 就绪后填充。`slots` 和 `buffer_bytes` 限制驻留，以从首桶启动到最后消费完成为生命周期，容量包括本地分片。 |
| `reductions` | 单元写 `reduce` 和可选的每桶 `ready` 生产者。队列深度 `depth` 用满后等待最早的 RS；若提供 `continuation`，计算续点也受该约束。`replica` 指向后续副本 AR，`replica_lag` 允许延迟若干次 RS 提交，最后一批按队尾提交。`drain_to` 给出必须等全部归约完成的后续节点。 |
| `control` | 为外部 HCCL 调用声明 `clock_hz/cycles_per_command/engines`。用操作名、集合类型、本卡每桶发送字节区间筛选互斥规则。命令数为 `per_call + per_round × 轮数 + per_peer_batch × ceil((组大小−1)/peers_per_batch)`。汇合后按最早空闲控制处理器排队，再开始协议启动。命令和排队都不消耗数据端口。参数不明时同时报告关闭、低、高三种场景。 |

需要逐桶语义时启用 `buckets`，控制处理器另需 `protocols`。压缩只适用于各通信组在不同卡上按 XOR 平移、各代表类内部计算和上游依赖相同的假设。按 `max_events` 和 `max_legs` 检查展开规模，默认分别为 25 万个事件和 400 万条腿。只给一张卡时不推断对端实测到达。异步 P2P、融合 EP 和可能提前发送的操作不应强行套同步屏障。已知具体路由和逐卡发包顺序时另跑[显式多卡回放](l4-replay.md)。

**读数顺序**

1. 检查 `schedule.resolved.json`、`summary.json` 的 `fsdp_buffers`、`fifo_edges`、`signal_edges` 和控制命令总量。`mgraph_max_error_s` 是基于仿真服务、实际调度顺序重解依赖图的最大时间戳差，只验证内部一致性。
2. 看 `events.csv` 的 `ready_s/start_s/body_start_s/active_s/end_s`。汇合前持有流，启动和控制排队期间不占端口。通信窗口是从开始到结束，`rendezvous_wait_s` 计早到等待，`control_queue_s` 计控制排队，`contention_s` 只计共享资源相对独占的增时。协议自身的就绪通知与慢卡等待分开建模。
3. `step_s = device_s + idle_s`，`device_s = compute_s + exposed_s`，`comm_s = overlap_s + exposed_s`。融合 EP 并入本地活动。`rank_wait_sum_s` 是代表卡各次调用的累计等待，`waiting_s` 是并集，`exposed_wait_s` 是未被本地工作遮蔽的等待，`wait_only_s` 还排除其他通信主体。这几项有包含关系。
4. `rank_events.csv` 列出各代表类。核实 `last_arrival_class` 和本组可对应的物理 `last_arrival_rank`。`mgraph_path.csv` 沿一条最长链回溯。多类时检查 `global_step_s`、`finishing_rank` 和 `global_positions_per_s`。代表卡首末时刻未必决定全局步时。时间线上的等待与控制轨道用于拆解已有窗口，不能加到活动并集。

### 前向和反向形状

对局部投影 `Y = X W`，X 为 T×I，W 为 I×O。按实际实现确认转置和输出布局。以下采用逻辑 dW 为 I×O。每一行有效工作均为 2TIO，不能由 FLOPs 相同就推断时延相同。

| 方向 | M | N | K | 要检查的量 |
|---|---:|---:|---:|---|
| forward、recompute | T | O | I | 局部有效行数、实际精度、权重复用、输出列尾块 |
| dgrad | T | I | O | 权重转置、K 分片循环、输入梯度写回 |
| wgrad | I | O | T | K 轴上的变长 token、FP32 部分和、分块归并与累加 |

- 使用[精细算子清单](../../../examples/training_dag_precision.yaml)中的 `gemm_policy: dataflow`。可用 `gemm_schedule: estimate` 保留历史估算，`replay` 在相同候选集逐波计算有效边缘、跨波预取、写回隐藏和最后一波，`search` 再扩大可行分块集。这里的 replay 只重算合成流水。精度验证按相同实现、方向、M/N/K、输入和输出 dtype 对齐，另列下界冲突、尾窗退步和未命中项。
- `fused_policy: staged` 下可设置 `moe.projection_policy: grouped`。只对非空专家按实际行数合并等深度的输出块。L2 起分别计算门控上投影、下投影、dX、dW 的 M/N/K 补齐和尾波，不把独立 GEMM 的 HBM 再计一次。`moe.backward.schedule: phased` 让每个梯度阶段按顺序占用资源，`pipelined` 保留阶段流水。通过 `wgrad_dtype: input|bf16` 指定乘法精度，dW 输出用 FP32。`split_k` 描述每专家权重梯度沿路由行的最大分区数，只有多分区才落盘并归并部分和。`accumulate` 只在需要读取已有梯度时启用。重复项先展开完整阶段链，分流比例按整次调用工作量分配。
- 若要从矩阵面板直接推算专家服务，将 `moe.projection_policy` 设为 `dataflow`。此时使用芯片参与核的峰值，忽略聚合 `moe.efficiency`。L2 起每个 M/N 输出块沿 K 读入有效输入面板，按 A 的列块复用、B 的行块复用分别累计。与融合流水的 L2 读量取较强约束，保持 HBM 账本。对照 `grouped` 可识别性能差异来自效率假设还是面板供给。
- `matrix_shapes.csv` 按配方展开，按 `recipe` 回连事件。普通矩阵的 `service_s` 表示每次调用。融合阶段只在首行给独占需求，不能跨形状重复计时。Flash 的 `masked_stage_unmasked_axes` 给出掩码之前的逐文档轴，实际服务仍按因果或滑窗访问计费，权重梯度分片可由 `original_rows` 回查。
- [局部算子生成器](../../../supernode_sim/fidelity_training_ops.py) 提供 `mhc_parts`、`engram_parts`、`router_parts`、`head_parts`。用本地行数、分支数、表行数、TopK 和分块后的实际投影生成 `Compute.refined`。保留已有投影，逐项核实前向、反向、索引搬移、清零和多块梯度累加。分支之间有其他工作或通知时拆成独立节点。只有实际输入确认为按行共享时，才能把逐元素散射索引改为逐行索引。

### 有向端口与通信重叠

用 [端口清单](../../../examples/training_dag_ports.yaml) 区分权重 AG（AllGather）、RS（ReduceScatter）、AR（AllReduce）和激活 AllToAllV、Dispatch、Combine。先按实际图建组，核实前后向、通信流和预取触发点，再核对端口。以下命令续用本节的三个变量。

```powershell
python $tool $study --graph $graph --ports examples/training_dag_ports.yaml --levels L4 -o outputs/dag-ports
```

端口模式需要同时启用 `buckets` 和 `protocols`。不指定 `--ports` 时仍使用原有聚合路径。L0 只输出端口资源下界，L1 以有效载荷计费，L2–L4 用每跳线字节计费。L4 对启用信用的域进行 Flit 补齐。按本卡双向平衡假设同步占用发送与接收端口，两个方向分别限速。每流同时消耗本卡接入 `access` 和所选路径 `SU` 或 `SO`，计算和通信仍共享 HBM。端口模型替换原先的聚合共享时间限制，保留独立服务下界。相反方向的资源不能直接相加作为单向带宽。

- `lanes` 指定三类链路各有几条等速通道，通道数不改变总带宽。未知接线先按单个等效通道，不能凭通道编号推断物理位置。每个 `routes` 键匹配图中 `op`，值中的 `family` 从 `ag/rs/ar/alltoallv/dispatch/combine/other` 选择，`port_class` 用于细分稠密、专家、层间或反向流量。路由计数 AR 和控制消息归 other。未指定的非融合 AllToAllV 计入 alltoallv，其余计入 other，检查 `summary.json` 中的 `unclassified_ops`。分类以操作语义为准，同流不同操作单独标注。
- `tx` 和 `rx` 可以独立指定 0 起通道列表。默认均匀条带化。例：将 `lanes.SU` 设为 2，给 `DenseRS` 写 `{family: rs, tx: {SU: [0]}, rx: {SU: [0]}}`，再给 `CombineGrad` 指定 0 或 1 号通道。若仅分开发送侧，接收侧仍可能共享瓶颈。固定通道数、每项可用通道数、方向和总容量，才能把同口与异口作为等预算对照。
- 可给 AllToAllV 的训练图配方写 `peer_bytes`，每桶一行，列按组成员顺序排列，本卡为 0，行和等于相应桶的发送量。只对非零对端计包头及尾包。省略时使用均匀对端假设。调度按集合调用在每个域的传输腿共享，增加对端数不会自动增加该集合的公平权重。完整收发矩阵、方向不对称和非本卡队列要用多卡窗口核对。
- `staged: true`（默认）按协议轮次调度，递归交换按 XOR 伙伴选择路径，环按输入的域内外字节比例并行条带化，AR 顺序执行 RS 和 AG。环按轮均摊流水中未隐藏的传播时间。启动与轮间空档保留流，不占用端口。每当有传输开始或结束，按各腿独占速率的比例执行多资源最大最小公平分配。独占基准也检查同一次调用两条腿对同一接入端口的竞争。`staged: false` 用于同图的整次调用对照，仍保留有向端口。
- `isolate: none` 是正常共享。`access`、`fabric`、`both` 分别在接入、转发、两处为权重和激活复制独立的容量约束，其他流同时占用两套预算，HBM 始终共享。每次重跑整步，取共享减隔离得到该条件下的净影响。这是增容对照，不能解释为仅配置 SL 就能得到的收益。分类隔离可能改变后续操作的就绪次序和重叠，局部增时不能相加推算整步。
- `max_legs` 默认每级最多一百万条通信腿。`keep_intervals: false` 关闭逐区间时序留存，保留汇总与守恒检查。大图可按级别分开运行。有向端口模式不直接套用整次调用的局部回放时长下界，避免把单个窗口的等待加到每轮。实际队列、首末包、SL 与信用反压用[多卡回放](l4-replay.md)做独立对照。

每级 `ports/` 下的 `pairs.csv` 按通信类型，`class_pairs.csv` 按子类，`pair_ports.csv` 按具体方向和通道。对比操作窗口交集、同时传输、同口传输、同口饱和四项，前者包含等待，后者要求该口有多个集合同时传输并触及容量。多方共享时，两项同时出现不能证明其中一项是另一项的唯一阻塞者。按组别或端口分别取时间并集，多组交集可以重叠。操作均值和配对均值是有效载荷 B/s，物理端口表采用线字节 B/s。看 `port_audit.json` 核对每条腿的进度、总量和端口速率上限；用 `bandwidth.csv`、`port_counters.trace.json` 复核局部时序。对照实测时，融合专家内核只能比较可见的整核交集，不能把核窗口当成持续发包。

### 分机制开关

图入口默认启用下表全部机制。`--baseline` 保留原始算子和聚合通信。`--mechanisms` 仅启用列出的项。原生均衡 `training-fidelity` 的默认行为保持不变，矩阵与融合细化也可单独通过 `operator_model` 使用。

| 开关 | 建模方式 |
|---|---|
| `dataflow` | 对应 `gemm_policy: dataflow`。在物理峰值、参与核数与缓冲区容量下选取分块，按 K 维流水、尾波、L1 常驻、跨核 L2 复用、L0C 双缓冲及 FixPipe 写回估算效率。L0/L1 使用必要读写和算术下界。L2 起展开分块，L3/L4 检查复用和控制器。常规矩阵不再重复乘 `compute_efficiency`。查看 `modeled_utilization`，不能把峰值上限当成实际利用率。默认 `fixed` 仍使用原有效速率。|
| `staged` | 对应 `fused_policy: staged`。FlashAttention 按因果或滑窗块统计有效与补齐配对，反向重算 QK、概率与 dK/dV 部分和。分组专家按 gate/up、SwiGLU、down、输入梯度与权重梯度分段。`moe.gate_cache` 可选 `save`、`checkpoint`、`recompute`，分别表示保存 gate/up、在图中显式重算后保存、反向内部重算。每段记录读写、向量和矩阵工作量，额外重算与有效 FLOPs 分列。|
| `primitives` | 使用 `refined` 替换 `parts`，可显式列出归一化、数据变换、梯度累加、分组矩阵更新等。已在融合核内部完成的工作避免重复填入。|
| `part_stages` | L1–L4 按选中链的子项逐段更新资源竞争，连续相同的重复项按 `repeat × fraction` 合并。关闭时将各段的服务和资源需求汇总为一个阶段。用 `legs.csv` 的 `stage/step/active_s/end_s` 检查阶段边界。L0 仍按总需求计下界。|
| `buckets` | 每个不同大小的桶单独排队，消费者等待最后一个桶完成。关闭时多次调用使用均分的总量。|
| `ordering` | 启用 `ordered_after` 附加依赖。基础 `deps` 始终有效，两类边均检查成环。|
| `protocols` | 递归交换、流水环、分层树广播、直接全交换或点对点。默认小消息满足二幂和 XOR 分配时用递归，其余大集合按 1 MiB 分块流水。可用 `algorithm` 声明匹配的算法。传播依赖与实际占用链路的时间分开，L2–L4 按消息尺寸使用包/信用探针。|
| `rendezvous` | 依赖 `protocols`。外部集合通信按组规模加入对数轮就绪通知传播。P2P 和融合 EP 不附加。它不模拟慢卡或真实主机下发。|

单独评估分段调度时，用 `--mechanisms dataflow staged primitives buckets ordering protocols rendezvous` 对比默认详细模式，两次使用相同的端口设置。核对 FLOPs、HBM 与通信字节守恒，并逐项比较计算、暴露通信和重叠。需要保留实测启动间隙、分析同流阻塞或重算组内等待时，使用独立的 [MGraph 回放](mgraph.md)。

若实现明确为严格 FP32 Router，配置 `role_dtype: {moe.router: fp32}` 和 `gemm_policy: dataflow`，图中的对应 GEMM 标为 `implementation: moe.router`，基础字段保留原有 FP8/BF16 供基线比较。FP32 峰值还受 Ascend 参与核数和每周期发射量限制。计算精度切换不修改权重驻留或通信字节。原生训练启用能耗时需另给 `energy.fp32_pj_per_flop`。

### 输出和复核

检查 `cases.csv`、`summary.json`、`graph.resolved.json.gz`、`L4/events.csv`、`L4/legs.csv`、`L4/recipes.json`，以及 Perfetto 的 `timeline.json` 或 `traces/L4.trace.json`。用 `node` 和 `bucket` 回查原始操作与分桶，用 `recipe` 查看实际分块、融合阶段及协议。L0 没有事件顺序。计算活动包含融合 EP，暴露通信只计无计算覆盖的外部通信并集。各 HCCL 窗口累计时间可以重叠，不可直接相加算步时。比较同图端点字节、有效工作量与关键阶段，并单列新增的辅助工作和重算。

Python 接口 `Compiler(study, graph, 4, policy).run(bind=callback)` 先生成初始时序，再将任务及初始时序传给回调。回调使用下文的 `bind_dag` 按单次调用 ID、通信组和字节匹配独立回放。未绑定的同形状操作必须保持原服务需求。原生均衡训练的分阶段表为 `kernel_stages.csv`，以 `kernel_id` 关联 `kernel_breakdown.csv`，阶段独占时长有流水重叠。

## 算力与数据流

- 在训练清单内写 `operator_model`，也可用 `--operator-profile 文件` 传入其内部映射。需要 `source`。同一份清单中不能再引用旧三族形状的 `ascend.kernels` 捕获。可同时使用不含捕获的 Ascend 微架构参数。
- `rules` 的匹配键为实现名 `implementation`、阶段 `phase`、输入 `dtype`、输出 `output` 和实际 `m,n,k`。阶段为 forward、recompute、dgrad、wgrad。输入可用 fp8、bf16，输出另支持 fp32。未命中回退到当前硬件有效效率。命中后替换效率，保留物理峰值与核数上限。可单独给出 `floor_us`，作为设备服务下界。不要把含主机、其他流等待或跨卡同步的总时长写入这个下界。
- 原生整步使用 `attention.q/k/v/output`（例如 `attention.q`）、`moe.router`、`moe.shared.gate_up`、`moe.shared.down`、`output` 作为投影实现名。按前向、完整重算、输入梯度、权重梯度分别计费。默认工作权重 `weight_dtype: fp8` 含 1/32 比例尺，改为 bf16 会同步调整权重驻留、预取与 AG。梯度 `gradient_dtype: bf16` 可选 fp32，影响驻留、归约与外层同步。工作权重默认决定计算精度，`role_dtype` 可对投影、flash 和 megamoe 单独覆盖本地计算，通信精度不随之变化。梯度矩阵输出按 FP32 累加。混合计算下报告相应类型峰值的理想用时占比。需要能耗时 BF16 须提供 `energy.bf16_pj_per_flop`，向量运算另给 `vector_pj_per_op`。
- `tile: [M,N,K]` 选分块，`reuse: [行块数,列块数]` 描述 K 维同步推进、同组跨核共享 L2 输入面板的假设。两项均可按匹配规则覆盖。L2 按每个 tile 的读取量计费，L3/L4 指定 reuse 后按每组每面板一次填充计 HBM，仍按每核读取计 L2。检查组大小、L2 容量、L1、L0 与 AIV UB。该假设不保证真实替换策略，缺少复用依据时省略，保留冷缓存抽样。L2 样本命中率仅用于诊断。不能用 `min(原始字节, 实测时间 × 峰值带宽)` 消去不一致。
- 保留计算、访存、流水与实测时长四个约束，取同时满足它们的服务下界。L0 不使用经验时延或启动成本。L1–L4 调度前才应用服务变化。分组计算的额外访存可改变 HBM 流量估计，不能改变有效训练 FLOPs。计算阶段的分项占比按服务需求分摊，分项不是板上逐指令顺序。

## 按运行拟合

```powershell
python skills/supernode-modeling/scripts/fit_training_kernels.py examples/training_fidelity_multirank.yaml examples/training_kernel_samples.yaml -o outputs/shape-fit
python -m supernode_sim training-fidelity examples/training_fidelity_multirank.yaml --operator-profile outputs/shape-fit/operators.json --levels L4 -o outputs/shape-check
```

[测量清单](../../../examples/training_kernel_samples.yaml) 分开指定 fit_run、check_run 与候选 tile。每个形状用拟合组的单次设备调用时长中位数，先核对补齐计算的峰值下界，再在候选分块和物理效率范围内比较完整流水服务。只在冻结规则后读取对照时间。检查 `scores.json` 的匹配范围、下界冲突、候选失败原因、逐形状误差与未匹配形状。MAE 按不同形状等权。导入时核对算力、时钟和存储参数，模型或实现变化后重新验证。若真实算子实现名与原生清单角色不同，在窗口内指定实际实现，或在有实现身份依据时建立明确映射。

## 融合算子和小算子

预测 Ascend MegaMoE **整核**时，使用[单算子入口或带融合 EP 的训练图](megamoe.md)。原有的 `kernel.kind: megamoe` 表达本地专家工作，不能单独推断 Dispatch 与 Combine 的字节、时序和暴露。如需在已有图中启用前向面板复用，设置 `fused_policy: staged`、`moe.projection_policy: dataflow` 和 `moe.panel_policy: paired`。按实际输出的 `paired` 核对是否命中。容量不足或多出尾波时沿用原列块，普通 GEMM 和专家 dX、dW 的分块保持原样。

在显式窗口的 `kind: compute` 操作里指定 `kernel`。与 `duration_us` 或 `family + fraction` 三选一。同一操作在多个 rank 上引用相同工作量。各卡有不同行数时可拆成各自的本地操作并用同流顺序衔接。

| kernel.kind | 关键字段和计算口径 |
|---|---|
| gemm | 签名与规则一致。输入和输出按各自字节计费，FP32 累加不随精度缩减 |
| flash | `lengths` 给出按文档切分的长度，`window` 含自身，缺省为全局因果。另给 heads、kv_heads、qk_dim、v_dim、partitions。按实际因果位置对和分块访问计算 QK、PV、softmax 与 KV 复用，不写回整张分数矩阵。反向考虑 dQ、dK、dV。partitions 是工作量均分数；输入已是单卡维度时不再除 CP |
| megamoe | 本地专家的 `rows` 列表、hidden、intermediate、dtype、phase。将门控、上投影与下投影联合计费。每专家分别补齐，零行不触发权重访问。整步可给 `moe.rows`，必须匹配本地专家数与总路由行数，否则使用均衡整数分配。`rows_per_tile`、`weight_reuse`、`spill_bytes_per_element` 控制组装和中间落盘。网络 dispatch/combine 仍在通信图中，只计一次 |
| router、quantize、transpose、scatter、norm、activation | `elements`、dtype、可选 top_k、launch_us。路由打分 GEMM 独立。可用 `bytes_moved` 与 `operations` 替换分析量，适配真实索引、转换和搬运实现 |
| barrier | kernel 内用正的 `launch_us` 表示本地固定开销，零网络需求。需要等所有参与卡时用顶层 `kind: barrier`，等待各卡本地前驱和 ready_us，避免再加同一段等待 |

清单的 `flash` 可选 query_tile、key_tile、kv_reuse、efficiency 和 softmax_ops_per_pair。`moe` 可另给 efficiency 和 launch_us。不同于按通信块拆 GEMM，改变 `moe_chunks` 不改变每个专家的数学工作量和本地权重读取模板。仅将未覆盖的小算子填入 `auxiliary_per_layer`，这里每项每层每步一次。已知本地 Adam 有效速率可设置 `adam_effective_Bps`，不会调整全局 HBM。分组和融合函数是有容量约束的分析模型，需要实际行数、分块和独立实测确认。

## 将局部结果传回整步

显式窗口可选 `step_feedback: {target: fsdp_ag_expert, rank: 0, operations: [expert_ag], repeats: 1}`。目标可用 fsdp_ag_dense、fsdp_ag_expert、fsdp_rs_dense、fsdp_rs_expert、dp_gradient_ar、cp_kv_and_dkv、ep_dispatch_combine。后两种在窗口中用 AllToAllV。要求实际集合通信类型、组大小、组成员和布局相符，同一目标的通信主体不能交叠。默认按[全组通信主体](l4-replay.md#将通信主体回填到整步)回填，`rank` 用于校验组成员和布局。覆盖率为组内每卡平均有效发送量乘次数除以原目标的每卡发送量，超过总量会拒绝。仅复现历史选卡结果时用 `mode: rank_window`。

只替换该比例的旧服务，保留未覆盖部分。重新计算预取和暴露、阶段图、吞吐、MFU、分域流量、投影包数、能耗和 Trace。不会把背景流、整个窗口或消费者等待再次追加到步时。原始候选在 `l4_reference`，调整后的结果在对应 `cases[]`，`replay_feedback` 给出覆盖率和净变化。对同一目标内部启动占比很不同的样本，应改用下述逐事件绑定。多卡局部样本不等价于全网同时回放。

已有逐层依赖图时，用 [bind_dag](../../../supernode_sim/fidelity_feedback.py) 绑定 [多流调度](training-fidelity.md#多流通信与带宽竞争)。调用 `bind_dag(events, window, rank, {event_id: [op_name]})`，返回新图。每个目标须提供 collective、ranks 及各 leg 的实际 `size` 字节，精确匹配操作与发送量。窗口时长作为并行的无带宽时间下界，原资源需求和依赖保留，超过已有服务才会推迟完成。不能把整个多卡窗口的等待软加到每个消费者。运行 `replay` 后对照关键消费者、字节守恒及整步变化。

<!-- provenance: supernode-modeling/v1/d6bf996b8dc352d3b2383447da0d52a3 -->
