# 01　超节点仿真 Skill 整体架构

**整体架构**　·　[02 训练多级架构](02-training-fidelity.md)　·　[03 实现方案](03-implementation.md)　·　[04 设计原理](04-design-rationale.md)　·　[05 TorchTitan 训练流程](05-torchtitan.md)

> 本轮核对到提交 `d136579`，涵盖 `ffdcc8d` 的训练 DAG 联合调度，以及后续资源分配、端口审计和跨级复用更新。以下路径相对仓库根目录。图中箭头表示数据流。

[supernode-modeling](../../skills/supernode-modeling/SKILL.md) 负责把建模问题转成可复跑的实验。[supernode_sim](../../supernode_sim/) 负责计算。二者之间最重要的选择是**用什么输入表示工作负载，在哪个范围内还原执行顺序**。原生场景可以追踪显式资源图，规则 MoE 训练可以压缩重复工作，已有训练轨迹则可用于重建依赖、校准或回放。

**训练预测有两条主路径。** 规则 MoE 用 `training-fidelity`，从模型形状推导整步工作量。异构多流训练用 [训练 DAG 联合调度](../../skills/supernode-modeling/references/training-execution.md)，从算子和通信的有向无环图出发，按需要加入主机、板内、物理网络和连续多步。两者都支持 L0–L4，级别表示局部建模粒度。是否能定位某张慢卡、某条共享上联或某步检查点，取决于提供的结构与调度范围。

例如，同样是“通信慢”，权重迟迟没有提交、组内另一张卡还没到、数据已经发送却在争抢上联，都会拉长通信窗口。要区分这三种原因，需分别核查主机队列、各卡到达时刻和有向链路的实际传输。

## 1. 从问题到结果

```mermaid
flowchart TB
    Q["问题、指标与证据"] --> S["supernode-modeling<br/>整理输入、选择模型、解释结果"]
    S --> T["supernode-topology<br/>成员、链路与路由"]
    T --> C["原生 Config"]
    S --> W["本地工作台或 CLI / Python"]
    W --> C
    S --> F["独立训练清单 FidelityStudy"]
    S --> D["无时长训练图<br/>结构、工作量与数据依赖"]
    S --> P["已对齐的带时长轨迹"]
    S --> X["扩展效率、数据集与可靠性研究"]
    C --> B["按任务构造事件图<br/>算子、通信、资源、张量生命周期"]
    B --> E["解析估算 graph_estimate"]
    E -->|simulate| R["离散事件执行 engine.simulate"]
    F --> L["训练工作量与容量检查"]
    L -->|L0| LB["资源下界"]
    L -->|L1–L4| M["服务时间模型与 MGraph 调度"]
    F -->|资源参数与算子模型| A["训练 DAG 编译<br/>负载、连续更新、分桶与分组"]
    D --> A
    A --> J["联合调度<br/>主机、板内、端口与物理网络"]
    J --> K["逐卡活动、等待与关键路径复核"]
    P --> Y["MGraph 基线复现与反事实回放"]
    E --> O["各入口的结果、报告与诊断"]
    R --> O
    LB --> O
    M --> O
    K --> O
    Y --> O
    X --> O
    O --> V["核对来源、守恒关系与留出误差"]
    V -.->|更新假设并复跑| Q
```

图中原生分支画的是普通全图路径。请求服务、流式推理和候选搜索对这条路径的复用方式不同，见第 3 节。规则训练和异构 DAG 共用资源清单格式。DAG 由图提供实际层、微批、算子和通信组，容量仍需单独核算。带时长回放则直接使用已有时序研究局部修改。

| 层次 | 主要职责 | 代码与资料入口 |
|---|---|---|
| Skill 编排 | 识别训练、推理、服务或拓扑问题，确认目标、单位、输入来源和待验证假设 | [SKILL.md](../../skills/supernode-modeling/SKILL.md) 规定选路，[references](../../skills/supernode-modeling/references/) 说明口径，[scripts](../../skills/supernode-modeling/scripts/) 提供启动、导入、评估及回放工具 |
| 交互与配置 | 保存场景、解析特性与校准项，分发原生命令和独立研究命令 | [cli.py](../../supernode_sim/cli.py)、[config.py](../../supernode_sim/config.py)、[features.py](../../supernode_sim/features.py)、[web_worker.py](../../supernode_sim/web_worker.py) |
| 工作负载与资源 | 将张量、并行分组、物理放置和路径转换成工作量、资源需求或训练服务预算 | [components.py](../../supernode_sim/components.py)、[rank_layout.py](../../supernode_sim/rank_layout.py)、[topology.py](../../supernode_sim/topology.py)、[训练工作量](../../supernode_sim/case_studies/weak_scaling/performance.py) |
| 计时与调度 | 根据问题选择资源估算、全图离散事件、分级服务预测、训练图争用或反事实回放 | [analysis.py](../../supernode_sim/analysis.py)、[engine.py](../../supernode_sim/engine.py)、[training_fidelity.py](../../supernode_sim/training_fidelity.py)、[mgraph.py](../../supernode_sim/mgraph.py) |
| 训练 DAG 联合调度 | 从无时长图构建分桶作业，按参与卡和有向资源共同推进，在模拟结果上复核事件时钟 | [图编译](../../supernode_sim/fidelity_dag.py)、[分组与信号](../../supernode_sim/fidelity_dag_schedule.py)、[争用调度](../../supernode_sim/fidelity_contention.py)、[逐级导出](../../supernode_sim/fidelity_dag_export.py) |
| 结果与验证 | 记录采用的配置、状态、时延、容量、流量和覆盖范围，比较同条件基线与独立观测 | [report.py](../../supernode_sim/report.py)、[fidelity_trace_export.py](../../supernode_sim/fidelity_trace_export.py)、[训练校准说明](../../skills/supernode-modeling/references/training-fit.md) |

## 2. 先选入口，再填配置

下表中的短命令接在 `python -m supernode_sim` 之后。脚本入口相对 `skills/supernode-modeling/scripts/`。不同入口的 YAML 有各自的结构，`validate` 只用于原生场景。

| 手头的证据与要回答的问题 | 推荐入口 | 可以据此判断什么 |
|---|---|---|
| 只有互联需求，想设计 SU 内部和 SO 域间连接 | [拓扑子 Skill](../../skills/supernode-modeling/subskills/supernode-topology/SKILL.md) 与 [build_topology.py](../../skills/supernode-modeling/subskills/supernode-topology/scripts/build_topology.py) | 拓扑规范、原生硬件配置和示意图。还需业务负载才能预测流量与时延 |
| 有完整模型和执行策略，想查 PP 气泡、梯度累积、激活重算、卸载、优化器和内存峰值 | `validate → estimate → simulate`，见[训练执行策略](../../skills/supernode-modeling/references/training.md) | 原生事件、资源竞争和生命周期。预训练、继续预训练、SFT、DPO、PPO/GRPO 的阶段与约束见[任务说明](../../skills/supernode-modeling/references/training-tasks.md) |
| 要筛选大规模规则 MoE 布局，或解释预取和慢卡 | `training-fidelity`，按需加 `--mgraph` | 同一训练步在 L0–L4 的资源和时序结果。逐层模式可追踪跨卡阻塞，详见[第 02 篇](02-training-fidelity.md) |
| 已知异构层、微批、通信桶和主机提交顺序 | [run_training_dag.py](../../skills/supernode-modeling/scripts/run_training_dag.py) 加 `--graph`，按需加 `--schedule`、`--ports` | 追到某个子操作通知、权重消费、梯度生产、设备入队和组内汇合。先选代表卡、手工对称类、自动等价类或逐卡展开 |
| 已知逐源专家行数、文档分段、激活迁移或多个更新的输入 | 同一 DAG 入口加 `--workload` 和 `--iterations` | 同时推导本地专家形状和收发矩阵，在一条时间线上计算预取、卸载回迁和同步检查点复制。参见[实现方案](03-implementation.md) |
| 想确定最长等待落在哪个梯度桶 | [summarize_training_waits.py](../../skills/supernode-modeling/scripts/summarize_training_waits.py) 读取已导出的 DAG 目录 | 在已建模的初始汇合中区分组内跨度与主卡等待，核对 P95、最后到达者和真正暴露的等待。未覆盖项留空 |
| 已有时间对齐的训练图，要比较改变某一算子的收益 | [run_mgraph.py](../../skills/supernode-modeling/scripts/run_mgraph.py) | 同任务的基线复现与修改后关键路径。跨硬件需重新估计服务时间 |
| 固定请求批次，想查首 token 和后续 token 的模型时延 | `simulate`，见[固定批次推理](../../skills/supernode-modeling/references/inference.md) | TTFT、TPOT、KV 容量、预填充和解码。模型时间不含到达排队 |
| 请求陆续到达，目标是客户端时延和达标吞吐 | `serve` 加独立 `--serving`，见[服务模型](../../skills/supernode-modeling/references/serving.md) | 隔离实例、先到先服务、固定成批下的排队、分位数和 goodput |
| 对比方案或反求最小规模、并行度 | `sweep`、`size-su`、`feedback` | 推理按时延约束筛选，训练固定全局 batch 并按步时或 MFU 复核。可用 `--audit` 对照声明网格 |
| 逐张量分片或大规模训练寻优 | `smart-sharding`、`training-fidelity --search` | 张量图用反向动态规划和代表卡事件复核，分级清单在每个模型和卡数组内用 MGraph 复核。[选择方式](../guides/skill.md#选择反向寻优方式) |

另有三条训练研究路径，适合把单步结论扩展到不同规模或更长时间。

- [training-scaling](../../supernode_sim/training_scaling.py) 可按原生基线逐候选执行，强扩展固定全局 token，弱扩展固定每卡 token，比较扩展效率。
- [training-weak-study](../../supernode_sim/case_studies/weak_scaling/report.py) 使用数据集分桶、单卡长度和恢复假设。缺少数据集时可生成研究计划，`awaiting_dataset` 表示仍缺实际负载。
- [training-reliability](../../supernode_sim/training_reliability.py) 从给定健康步时和故障条件出发，比较恢复策略、损失时间及有效训练进度。原生预训练另有事件级故障路径，见[故障模型](../../skills/supernode-modeling/references/training-faults.md)。健康步的 MFU 不能直接代表长期 Effective MFU。

## 3. 原生仿真如何工作

**输入和放置。** `Config` 描述模型、硬件、执行策略、负载、目标和来源。执行时先确定逻辑 rank 到物理 NPU 的映射，再由拓扑解析通信路径。SU 是 Scale-up 互联的一组卡，SO 是连接这些组的 Scale-out 网络。原生显式图可以进一步描述 SO 分区与有向链路。分级训练清单只接收规则组几何和域级参数，不能直接把任意显式图传给它。

**构图。** [analysis.compile_graph()](../../supernode_sim/analysis.py) 优先处理显式训练任务，随后按配置选择预填充与解码分离、投机解码、结构化模型或参数预算模型。结构化配置能按张量和组件归因，只有参数总预算时归因更粗。原生 [Graph](../../supernode_sim/core.py) 中的事件记录前驱、启动开销和资源工作量，资源带有容量，分配与释放记录张量生存期。算子处理次序为子算子 trace 展开、可选 megakernel 融合、匹配 kernel profile。

**估计与执行。** `analysis.run()` 先构图，再做 `graph_estimate()`。估计同时检查依赖路径和各资源独占工作量，最早开工时的内存峰值是一种乐观排程的结果，不能用作普适的容量拒绝条件。`simulate` 继续进入 [engine.simulate()](../../supernode_sim/engine.py)，按依赖、执行槽位和内存准入推进事件，在共享资源上分配速率，再由执行记录判断步时、吞吐、容量和指定目标是否满足。

**其他入口如何复用。** [服务仿真](../../supernode_sim/serving.py) 在请求到达和批次调度外层复用模型执行。[流式推理](../../supernode_sim/streaming.py) 按组件屏障构造小图，适用于满足限制的大规模结构化推理。Web worker 可按[选择条件](../../supernode_sim/web_streaming.py)切换到流式路径。训练、包级、megakernel 和预填充解码分离走普通执行路径。工作台的常规任务是 `estimate`、`simulate`、`serve`，另有专用案例。分级训练使用 CLI 或 Python API。

### 同样叫“分包”，建模范围有多大

| 路径 | 显式表示的对象 | 最适合验证的现象 |
|---|---|---|
| 原生 `hardware.packet_simulation` | 固定路由上逐包、逐跳、存储转发，无界 FIFO | 指定拓扑下的包头、尾包、队列和最后一包交付。该路径没有 PFC/ECN 拥塞控制 |
| 分级 `network_probe` | 每个通信族按 SU/SO 取代表消息，限制采样窗口 | 多跳填充、有限队列、暂停、调速与信用窗口对服务时间的影响。无法定位真实交换机端口 |
| `--l4-replay` | 指定多卡窗口、环序、分块消息、端口、缓存和信用 | 提前发送、同端口排队和局部依赖。显式配置 `step_feedback` 后才能改变整步结果 |
| 训练 DAG 加 `--ports` | 按访问、SU、SO 和 TX/RX 方向描述端口及其共享关系 | 区分多流 HCCL 的窗口重叠、实际同传和带宽饱和。只有操作窗口相交，尚不能认定同向端口争用 |
| DAG 的 `windows` | 给选定的 AG、RS、AR 桶建立局部物理组，将各轮服务放回外层图 | 在大图内评估一小组集合的环序和分层。组间共享远端上联需要全卡展开 |
| DAG 的 `physical` | `ranks.mode: full` 加 `--ports`，按卡、主机、机柜与平面映射链路，按轮调度 | 比较多组并发时上下行争用和对端收发。采用流体分配及网络探针，逐包信用与队列次序另查 `--l4-replay` |

`windows` 与 `physical` 在同一份调度清单中互斥。原生拓扑子 Skill 生成的 `hardware`、DAG 的 `physical.placement` 和 L4 多卡回放的局部操作清单分别有自己的输入格式。详见[原生分包](../../skills/supernode-modeling/references/packet-simulation.md)、[DAG 物理互联](../training-fidelity/physical-fabric.md)与 [L4 多卡回放](../../skills/supernode-modeling/references/l4-replay.md)。

## 4. 用一份原生训练场景检查整条路径

在仓库根目录使用已有项目环境。Windows 下可直接运行以下 PowerShell 命令。

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -m supernode_sim validate examples/demo_training.yaml
& $py -m supernode_sim estimate examples/demo_training.yaml -o outputs/architecture-check/estimate
& $py -m supernode_sim simulate examples/demo_training.yaml -o outputs/architecture-check/simulate
```

[示例](../../examples/demo_training.yaml) 使用 4 卡、PP=2、DP=2、FSDP=2、梯度累积 3 和两个训练步，开启激活重算与优化器卸载。当前合成算例的 `estimate` 返回 `estimated`，`simulate` 返回 `feasible`。两步合计约 0.341422 s，平均步时约 0.170711 s。比较时先统一步数，`duration_s` 是整段时长，`step_time_s` 才是每步平均值。

| 要核对的内容 | 原生输出 | 分级训练对应输出 |
|---|---|---|
| 实际配置和假设 | `config.resolved.json`、`result.json` 的 `sources` 和 `assumptions` | `result.json` 的 `config` 与每项 `cases[]` 的 `inventory`、`workload` |
| 是否可行、瓶颈在哪 | `status`、`slo`、`metrics`、`training_summary.json` | 先查逐项 `status/reason`，再看 `resource_bounds_s` 或 `traffic_by_axis`、`mgraph` |
| 时间与容量证据 | `events.csv`、`resources.csv`、`memory_peaks.csv`、`timeline.json`，具体文件依导出模式 | `cases.csv`、`step_activity.csv`、`operator_trace.html` 和按模式生成的 MGraph 表 |
| 是否足以支持决策 | 核对实现、拓扑和校准覆盖范围 | 核对局部样本、投影规模、调度模式和留出验证，见[第 04 篇](04-design-rationale.md) |

两类结果只在负载、精度、并行组、重算和计时边界一致时才适合对照。这个原生例子含 PP 和梯度累积，不能拿来校验规则 MoE 五级算例的绝对步时。

## 5. 沿一条训练 DAG 追查延迟

以[八卡联合调度示例](../../examples/training_dag_joint.yaml)为例。研究的是一个训练块在四台主机、两个机柜、两个网络平面上的三次连续执行。原始图未包含损失和优化器，这里的“更新”只表示执行一次所给图及其附属拷贝。

1. **从负载确认工作量。** [文档分段、专家路由和激活迁移](../../examples/training_dag_workload.yaml)决定计算形状、跨卡发送量和主机链路工作。先查 `workload_audit.json`，确认同一批专家行数同时驱动计算与通信。
2. **沿事件确认谁在等谁。** 从 `updates.csv` 找到最慢更新，在 `rank_events.csv` 与 `mgraph_path.csv` 沿前驱回溯。用 `group_coverage.csv` 判断哪些桶有可比较的到达时刻，再用 `waits.csv` 找主卡等得最久的桶。
3. **回到共享资源。** 主机提交或排队看 `host.json`，卡内搬运看 `board.csv`，收发和共享上联看 `rank_legs.csv` 与 `ports/`。主卡的 `events.csv` 和 `timeline.json` 不能代表所有卡的链路占用。
4. **把两种耗时分开。** `global_step_s` 表示模拟任务在所有参与卡上完成的时间。[性能基准](../../scripts/benchmark_training_dag.py)的 `median_s` 表示仿真器在本机花费的时间。比较实现速度之前，先确认事件、关键路径和端口统计都一致。

原生路径详见[原生架构详解](../architecture/simulation-architecture.md)与[函数级流程图](../architecture/simulation-function-flows.md)。训练路径可依次查看[两种建模范围](02-training-fidelity.md)、[输入与复跑命令](03-implementation.md)、[控制变量实验](04-design-rationale.md)和 [TorchTitan 采集映射](05-torchtitan.md)。
