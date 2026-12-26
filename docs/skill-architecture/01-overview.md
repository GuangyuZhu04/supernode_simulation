# 01　超节点仿真 Skill 整体架构

**整体架构**　·　[02 训练多级架构](02-training-fidelity.md)　·　[03 实现方案](03-implementation.md)　·　[04 设计原理](04-design-rationale.md)　·　[05 TorchTitan 训练流程](05-torchtitan.md)

> 以当前仓库工作区为准。基线提交为 `2cc30db`，包含本地尚未提交的 MGraph、训练 DAG 和端口模型等实现。以下路径相对仓库根目录。架构图表示数据如何流动，具体调用顺序见源码链接。

[supernode-modeling](../../skills/supernode-modeling/SKILL.md) 负责把建模问题转成可复跑的实验。[supernode_sim](../../supernode_sim/) 负责计算。二者之间最重要的选择是**用什么输入表示工作负载，在哪个范围内还原执行顺序**。原生场景可以追踪显式资源图，规则 MoE 训练可以压缩重复工作，已有训练轨迹则可用于重建依赖、校准或回放。

例如，同样问“扩到十万卡后训练为什么慢”，只拿到硬件速率和模型形状时，可以先估计跨域流量和步时下界。若要点名某张卡造成等待，还需要并行组、调用次序和各卡差异。若要判断两个通信流是否争用同一个端口，还需要端口方向、路由和实际传输区间。

## 1. 从问题到结果

```mermaid
flowchart TB
    Q["问题、指标与证据"] --> S["supernode-modeling<br/>整理输入、选择模型、解释结果"]
    S --> T["supernode-topology<br/>成员、链路与路由"]
    T --> C["原生 Config"]
    S --> W["本地工作台或 CLI / Python"]
    W --> C
    S --> F["独立训练清单 FidelityStudy"]
    S --> D["训练图或已对齐轨迹"]
    S --> X["扩展效率、数据集与可靠性研究"]
    C --> B["按任务构造事件图<br/>算子、通信、资源、张量生命周期"]
    B --> E["解析估算 graph_estimate"]
    E -->|simulate| R["离散事件执行 engine.simulate"]
    F --> L["训练工作量与容量检查"]
    L -->|L0| LB["资源下界"]
    L -->|L1–L4| M["服务时间模型与 MGraph 调度"]
    D --> A["无时长 DAG 预测或带时长回放"]
    E --> O["各入口的结果、报告与诊断"]
    R --> O
    LB --> O
    M --> O
    A --> O
    X --> O
    O --> V["核对来源、守恒关系与留出误差"]
    V -.->|更新假设并复跑| Q
```

图中原生分支画的是普通全图路径。请求服务、流式推理和候选搜索对这条路径的复用方式不同，见第 3 节。`training-fidelity` 有独立的输入校验、计时和报告逻辑。

| 层次 | 主要职责 | 代码与资料入口 |
|---|---|---|
| Skill 编排 | 识别训练、推理、服务或拓扑问题，确认目标、单位、输入来源和待验证假设 | [SKILL.md](../../skills/supernode-modeling/SKILL.md) 规定选路，[references](../../skills/supernode-modeling/references/) 说明口径，[scripts](../../skills/supernode-modeling/scripts/) 提供启动、导入、评估及回放工具 |
| 交互与配置 | 保存场景、解析特性与校准项，分发原生命令和独立研究命令 | [cli.py](../../supernode_sim/cli.py)、[config.py](../../supernode_sim/config.py)、[features.py](../../supernode_sim/features.py)、[web_worker.py](../../supernode_sim/web_worker.py) |
| 工作负载与资源 | 将张量、并行分组、物理放置和路径转换成工作量、资源需求或训练服务预算 | [components.py](../../supernode_sim/components.py)、[rank_layout.py](../../supernode_sim/rank_layout.py)、[topology.py](../../supernode_sim/topology.py)、[训练工作量](../../supernode_sim/case_studies/weak_scaling/performance.py) |
| 计时与调度 | 根据问题选择资源估算、全图离散事件、分级服务预测、训练图争用或反事实回放 | [analysis.py](../../supernode_sim/analysis.py)、[engine.py](../../supernode_sim/engine.py)、[training_fidelity.py](../../supernode_sim/training_fidelity.py)、[mgraph.py](../../supernode_sim/mgraph.py) |
| 结果与验证 | 记录采用的配置、状态、时延、容量、流量和覆盖范围，比较同条件基线与独立观测 | [report.py](../../supernode_sim/report.py)、[fidelity_trace_export.py](../../supernode_sim/fidelity_trace_export.py)、[训练校准说明](../../skills/supernode-modeling/references/training-fit.md) |

## 2. 先选入口，再填配置

下表中的短命令接在 `python -m supernode_sim` 之后。脚本入口相对 `skills/supernode-modeling/scripts/`。不同入口的 YAML 有各自的结构，`validate` 只用于原生场景。

| 手头的证据与要回答的问题 | 推荐入口 | 可以据此判断什么 |
|---|---|---|
| 只有互联需求，想设计 SU 内部和 SO 域间连接 | [拓扑子 Skill](../../skills/supernode-modeling/subskills/supernode-topology/SKILL.md) 与 [build_topology.py](../../skills/supernode-modeling/subskills/supernode-topology/scripts/build_topology.py) | 拓扑规范、原生硬件配置和示意图。还需业务负载才能预测流量与时延 |
| 有完整模型和执行策略，想查 PP 气泡、梯度累积、激活重算、卸载、优化器和内存峰值 | `validate → estimate → simulate`，见[训练执行策略](../../skills/supernode-modeling/references/training.md) | 原生事件、资源竞争和生命周期。预训练、继续预训练、SFT、DPO、PPO/GRPO 的阶段与约束见[任务说明](../../skills/supernode-modeling/references/training-tasks.md) |
| 要筛选大规模规则 MoE 布局，或解释预取和慢卡 | `training-fidelity`，按需加 `--mgraph` | 同一训练步在 L0–L4 的资源和时序结果。逐层模式可追踪跨卡阻塞，详见[第 02 篇](02-training-fidelity.md) |
| 已知异构层、微批、通信桶、流序或端口，缺少执行时长 | [run_training_dag.py](../../skills/supernode-modeling/scripts/run_training_dag.py) | 按结构预测代表设备的计算、传输与争用，可进一步声明调度和对称 rank 关系 |
| 已有时间对齐的训练图，要比较改变某一算子的收益 | [run_mgraph.py](../../skills/supernode-modeling/scripts/run_mgraph.py) | 同任务的基线复现与修改后关键路径。跨硬件需重新估计服务时间 |
| 固定请求批次，想查首 token 和后续 token 的模型时延 | `simulate`，见[固定批次推理](../../skills/supernode-modeling/references/inference.md) | TTFT、TPOT、KV 容量、预填充和解码。模型时间不含到达排队 |
| 请求陆续到达，目标是客户端时延和达标吞吐 | `serve` 加独立 `--serving`，见[服务模型](../../skills/supernode-modeling/references/serving.md) | 隔离实例、先到先服务、固定成批下的排队、分位数和 goodput |
| 对比方案或反求最小规模、并行度 | `sweep`、`size-su`、`feedback` | 在已检查候选中找满足约束的布局。`feedback` 以推理 TTFT/TPOT 约束搜索，和训练窗口反馈含义不同 |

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
| 训练 DAG 加 `--ports` | 代表卡的有向发送和接收端口、资源路径、共享带宽 | 多流 HCCL 的同时传输与饱和。只有操作窗口相交，尚不能认定同向端口争用 |

详见[原生分包](../../skills/supernode-modeling/references/packet-simulation.md)、[L4 多卡回放](../../skills/supernode-modeling/references/l4-replay.md)和[训练算子与端口](../../skills/supernode-modeling/references/training-operators.md)。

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

进一步查阅 [原生架构详解](../simulation-architecture.md) 与 [函数级流程图](../simulation-function-flows.md)。下一篇从一条训练序列开始，追到七类通信如何改变整步时延。
