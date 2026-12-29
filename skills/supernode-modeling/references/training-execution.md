# 训练 DAG 联合调度

涉及共享专家、分块分发与合并时，先看 [MegaMoE 的调度、搬运与统计](megamoe.md)。`run_training_dag.py` 在有事件的级别按主卡、迭代、阶段和层导出 `megamoe.csv`，时间字段以毫秒计。它与 `events.csv` 的秒、时间线的微秒分开使用。

用于多条计算通信流、FSDP 分桶、混合专家、异构卡负载和真实链路放置。规则的大规模均衡图仍可用 [training-fidelity 和 MGraph](mgraph.md)。如果手头只有单卡汇总数据，先跑代表卡并标记不能验证的等待。除非有独立测量，示例里的布线、周期数、缓存与吞吐都只能用作敏感性假设。

## 可直接运行的示例

从仓库根目录运行下列命令。Python 3.11+，依赖见 `pyproject.toml`。Windows 可将 `python` 换成 `.\.venv\Scripts\python.exe`。

```powershell
$tool = "skills/supernode-modeling/scripts/run_training_dag.py"
$study = "examples/training_dag_precision.yaml"
$graph = "examples/training_dag_synthetic.yaml"
$ports = "examples/training_dag_ports.yaml"
python $tool $study --graph $graph --ports $ports --levels L4 -o outputs/dag-base
python $tool $study --graph $graph --ports $ports --schedule examples/training_dag_adaptive.yaml -o outputs/dag-classes
python $tool $study --graph $graph --ports $ports --schedule examples/training_dag_joint.yaml --workload examples/training_dag_workload.yaml --iterations examples/training_dag_iterations.yaml -o outputs/dag-joint
python skills/supernode-modeling/scripts/summarize_training_waits.py outputs/dag-classes outputs/dag-joint
```

联合示例展开八卡、四主机、两机柜、两平面和三次连续执行。基础图只包含一个训练块，未描述完整模型和优化器。第二次执行在末尾增加同步检查点复制。省略 `--iterations` 只运行一次。先对比相同工作量的单项机制，再改变输入。完整联合示例不能直接用于估算真实盘古步时。

| 研究对象 | 传给 `--schedule` 的文件 | 先核对 |
|---|---|---|
| 手工对称类 | [training_dag_schedule.yaml](../../../examples/training_dag_schedule.yaml) | FIFO、通知和分桶 |
| 自动等价类 | [training_dag_adaptive.yaml](../../../examples/training_dag_adaptive.yaml) | 组内有效状态数、最晚到达者 |
| 主机下发与设备回压 | [training_dag_host.yaml](../../../examples/training_dag_host.yaml) | CPU 与运行时队列深度、提前准备比例 |
| 全卡物理调度 | [training_dag_physical.yaml](../../../examples/training_dag_physical.yaml) | 物理位置、环顺序、上联共享和 TX/RX 守恒 |
| 局部物理窗口 | [training_dag_window.yaml](../../../examples/training_dag_window.yaml) | 选中的调用 ID、单桶载荷、逐轮传输与外层就绪 |
| 板内多资源 | [training_dag_board.yaml](../../../examples/training_dag_board.yaml) | 容量作用域、读写方向、die 亲和、跨 die 字节 |
| 联合验证 | [training_dag_joint.yaml](../../../examples/training_dag_joint.yaml) | 关键链、四段活动、跨卡等待与缓冲峰值 |

## 1　通信分组和工作量

`graph.groups` 列出包含主卡的有序成员。用 `ranks.communicators` 为每个组族给出完整分区，例如 `cp: [[0,1],[2,3],[4,5],[6,7]]`。每个 rank 在此分区只出现一次，各组同宽，包含主卡的分组和原图顺序完全一致。未给出的规则二幂分组按 XOR 平移。非规则成员应显式给出。

- `mode: mask` 保留原手工压缩，`mask` 指定区分工作量的位。只适用于符合对称性假设的布局。
- `mode: adaptive` 从各卡实际计算配方、可选 `class_keys` 和通信路径特征开始划分，反复按同步组内对端状态的组成细分，直到稳定。相同代表类只计算一次。各类内部的资源和负载仍需相同。使用 `variants[].replace` 全局替换本卡的一种计算配方，或用 `variants[].by_node` 只改特定层、微批或调用。替换只接受结构化配方。
- `mode: full` 按每卡独立展开，适用于实测放置和多路径争用。准备在大规模使用压缩前，先在小窗对比两种模式的就绪、启动、主体开始、等待和完成时间。具有共享物理链路时用全展开或下文的局部窗口。
- `sync_ops` 选择一整类外部集合，`sync_nodes` 精确选择节点。每个桶独立汇合。若只有微批末尾一个桶需要组同步，不应把整个同名通信族都改为全组屏障。没有选中的首轮可独立启动。融合 EP 和 P2P 不强制初始汇合。物理模式后续各轮需要前一轮的全部发送完成。
- `group_coverage.csv` 的 `one_class` 表明该组在主卡视角中只有一种状态，`independent` 表示未启用初始汇合。没有建模的初始等待留空。若有真实收发进度，另看 `phase_wait_s`。只有同时建模了不同参与者和汇合条件，才能解释零到达差。用 `rank_partition` 的人口数和标签核实代表类覆盖；实际延迟不乘以类内卡数。

### 等待分位数与最晚到达成员

用 [summarize_training_waits.py](../scripts/summarize_training_waits.py) 读取一个或多个包含通信的 DAG 输出目录。该命令复核已保存的 L1–L4 记录，生成每级的 `waits.csv` 与目录级 `waits.json`。按主卡的 `cohort`、节点、通信组及桶编号关联，其他物理小组不会重复贡献主卡样本。不要将两张卡时间上相近的调用自动配对。

- `span_p95_us` 为同一组最早至最晚接纳的跨度 P95，`wait_p50_us` 和 `wait_p95_us` 为主卡等到本组最晚成员的时间。各个已建模桶等权，包含实算为零的等待，分位数按排序后相邻样本线性插值。
- `peak_phase`、`peak_node`、`peak_layer`、`peak_bucket` 和 `witness_rank` 指向最长正等待。成员为当前模型中符合最后到达类别的组内代表，多个并列者只显示一个。
- `wait_union_ms` 和 `exposed_wait_ms` 分别为等待并集和扣除本地活动后的等待并集。本地包括融合 EP。不同操作之间有重叠，整体数值从所有区间重算并与主图核对。没有多状态初始汇合样本时两项留空。逐轮协议等待另见 `phase_wait_s`。

## 2　事件、Autograd 和 FSDP

将 [无时长图](training-operators.md#无时长训练图) 的 `deps` 用于数据依赖，`fifo_streams` 表达流序，`signals` 用于异步事件。`{producer: 3, after_part: project, occurrence: 1, consumer: 2, notify_cycles: 40}` 表示第一个名为 project 的子项完成后发出信号。按一个配方项的全部 repeat 计一次发生。通知不会提前释放生产者的流，其他整节点消费者继续等最后一项。查 `part_record_s`、`ready_s` 和 `active_s`。L0 只做结构检查。需要启用 `part_stages`。

先细化计算分支，再确定参数所属模块。在 `prefetch[].units[]` 保留 `gather/consume/release`，可加 `reads: [{node: 7, through_bucket: 0}, {node: 9}]`。前者只需首桶，后者需全部桶。缓冲区会一直持有到所有使用者和声明的释放点都完成。原图已有的硬依赖仍生效。梯度归约按桶使用 `ready`，多个微批先局部累积时可改用 `contributions: [[12, 45], [13, 46]]`，每一行列出对应桶的全部生产者。只有真实的同步点才在图中放 RS 或 AR。CPU 侧有显式同步时要在 `host.hooks` 指明。

[主机与运行时](../../../docs/training-fidelity/host-execution.md)分别调度主机提交、Runtime 入队、每流描述符、设备依赖和 AICPU 预备。命令按 `control.rules` 筛选。可将固定命令数、`setup` 或 `all` 移到提前准备阶段；剩余部分在汇合后执行。每卡一套主机时间线。提交间隙、设备未记录时段和组内等待不可直接互相替代。

## 3　物理网络与局部替换

[物理模式](../../../docs/training-fidelity/physical-fabric.md)要求 `--ports` 和 `ranks.mode: full`。按 rank、主机、机柜、平面确定上行与下行共享资源。可用显式链路名称指定共用队列和非对称方向，用 `capacity_overrides` 描述已知降速。速率使用有效单向预算。若已实测上联可用带宽，避免再次乘收敛比。支持环序、多通道、分层 RS/AG/AR、递归交换、树广播及点对点和 AllToAllV。QoS 权重只用于有竞争的物理端口，不能将 SL 数字直接等同于带宽比例。明确路由模式下，逐跳传输以流体竞争和分级网络探针近似。真实逐包信用和队列顺序另用 [L4 显式窗口回放](l4-replay.md)。

对大图只细化少量热点集合时用 `windows`，与整图 `physical` 二选一。窗口的 `nodes` 指向原图 AG、RS 或 AR，`fabric.placement` 用组内 0 起序号。若已经设置多类卡，调用还须列入 `sync_ops` 或 `sync_nodes`。对每种桶大小独立展开整个物理组，在参与卡齐到的条件下测算每轮服务，替换旧传输腿后重新排程。外层仍控制实际到达差、启动命令、端点和内存竞争。保留原通信调用数和总字节，按真实分层重新分配 SU/SO 字节。只在单轮中各卡载荷相等且使用同一域时做此投影；跨轮可以换域。多调用同时争用远端上联、树的非均匀叶子、非对称矩阵等需切换完整物理模式。详见 `physical_windows.csv`。

多个 DP 组共用同一组主机上联时，需要同时展开各组，主机、机柜和超平面的容量只给一次。可在不改逻辑载荷的情况下对比 1、2、4、8 个并发组，并分别切换通信顺序和物理放置。记录全局最晚完成时间、跨平面载荷占比和各层端口负载下界。见[七柜双超平面单桶实验](../../../docs/training-fidelity/pangu-schedule-v3.md#七柜双超平面的单桶实验)。

## 4　板内与激活生命周期

[板内资源](../../../docs/training-fidelity/board-resources.md)将 AIC/AIV、MTE1/2/3、FixPipe、SDMA、L2、NoC、HBM 读写和跨 die 通路联合限速。`board.ascend_out_scope` 默认为 `chip`，只有已证实是每 die 口径或做单独敏感性测试时使用 `die`。显存和控制器计数未经核实前不要用吞吐目标反推带宽。

显式跨算子缓存用 `board.residency`，示意如下。生产者必须是具有明确写量的 Work 或 GEMM，消费者是单次 Work，两者在同一条 FIFO 流、同一组引擎 die 上。part 从 0 起。需有缓存驻留依据才应启用。

```yaml
board:
  residency:
    - stream: compute
      capacity_bytes: 1048576
      tensors:
        - name: packed
          size: 262144
          writer: {node: 1, part: 0}
          readers: [{node: 2, part: 0}]
```

按保留区域做整张量 LRU，写穿 HBM，L3、L4 和 L0 的资源下界计入显式命中的读取节省，L1、L2 保留冷读。未标记张量不能推断命中。查看 `l2_reuse.csv` 与 `board.csv`。这段 YAML 说明字段，节点号需要按实际计算图填写。

## 5　动态训练负载与连续更新

[负载文件](../../../examples/training_dag_workload.yaml)可以独立传给 `--workload` 或写在调度清单的 `workload` 下。

- `packing` 指定各节点真实文档长度，保持该卡合计 token 数不变。给定 `cp_group` 时整组共用相同上下文。
- `expert_flows` 的 `assignments` 按源卡和全局专家排列，每行总和等于本卡 token 数乘 top_k，计入本地路由。由同一份分配生成专家行数与逐桶 `matrix_bytes`。正向发出和反向回传按 `to_experts/to_sources` 指定方向。计算份额在同一方向合计为 1。零行专家跳过权重和矩阵工作，整卡无分配时保留零时长的依赖节点。所有对端都为空时应在建图阶段移除无流量的交换。当前矩阵按同一组内序号模板复用于同族各组，实际各组分布不同应分别建图验证。
- `activations` 指定保存生产者、回迁触发点、真正消费者和字节。根据 `host_links` 限制主机链路、双工和 DRAM。完整物理模式同主机各卡共用链路，代表类模式只核对各自的预算。缓冲峰值超过 `staging_bytes` 会报错，未模拟动态换出策略。

[连续更新文件](../../../examples/training_dag_iterations.yaml)传给 `--iterations`。在同一时间线上串接更新，复用模板或按步覆盖整个 `workload`，输入可提前一个更新。用 `input_bytes` 计 H2D 输入，`checkpoint_bytes` 计结束时同步 D2H 复制。未包含持久化存储、文件系统和数据解码。每步耗时取本次最晚结束与上次最晚结束之差。P50/P95 仅统计声明的序列，短样例不能替代真实长尾观测。按多卡展开时字节统计口径为已调度的代表卡之和。

## 6　交付与回归

1. 保留 `graph.resolved.json.gz`、`schedule.resolved.json`、每级 `study.json` 及端口输入。重跑解析后的图时不要再次传入负载和迭代参数，已展开的节点已包含这些工作。逐级生成事件和时间线，避免并存多套展开图。
2. 看 `group_coverage.csv`、`rendezvous.csv`、`rank_activity.csv`、`rank_events.csv`、`mgraph_path.csv`、`updates.csv` 和 `traces/*.trace.json`。物理模式端口汇总包含所有卡，`events.csv` 和主时间线仍只描述主卡。用 `rank_legs.csv` 查看所有方向。控制队列、跨卡汇合、协议轮间等待和共享资源增时分别列出。
3. 核实每张卡的仅本地活动、通算重叠、单路暴露、多路暴露和空闲之和。多步与不平衡运行还需要 `global_step_s` 与 `finishing_rank`。将设备活动、首末设备跨度、官方 Stage、主机墙钟分别评分，不能把缺失分项记为实测零。
4. 原任务先按完整事件和分组冻结预测，再读实测。对代表层、热点分桶、并发流、同类通信累计 WAPE、四项活动绝对误差和整步分别评分。保留不同触发条件和不同拓扑的退步项。详见[盘古跨卡调度验证](../../../docs/training-fidelity/pangu-schedule-v3.md)。

## 7　测量本地仿真耗时

比较引擎版本时，区分主机执行仿真所花的时间与模型预测的训练步时。用 [benchmark_training_dag.py](../../../scripts/benchmark_training_dag.py) 跑同一组 L4 输入。默认使用联合八卡三步样例，预热一次，测五次。计时覆盖编译、资源竞争调度、MGraph 复核和端口审计，不含读文件、输出摘要比对及结果导出。两次运行使用相同的 Python 环境、同一台机器和相同的预热与重复次数。

```powershell
# 旧版路径指向另一个可信的本地源码目录，需包含支持当前输入的 supernode_sim
python -X utf8 scripts/benchmark_training_dag.py --implementation-root ../previous -o outputs/dag-before.json
python -X utf8 scripts/benchmark_training_dag.py --compare outputs/dag-before.json -o outputs/dag-after.json
```

已有完整盘古归档时，两条命令均可附加 `--inputs outputs/pangu-schedule-v3/issue6/selected/L4`。输入目录需要 `study.json`、`graph.json.gz`、`schedule.json` 和 `ports.json`。长任务可先用 `--warmups 0 --repeats 1` 检查结果等价性，单次耗时容易受机器负载影响。主机中位耗时见 `median_s`，预测步时见 `prediction.step_s`。只有输入和预测摘要一致时才输出加速比。摘要逐项覆盖主卡及其他代表卡事件、阶段时钟、算子、关键路径、通信组和端口审计。

一次运行中只复用不随当前时刻变化的计算。相同工作负载可复用展开模板，同一环协议的各轮复用分片参数。活动流按顺序、资源需求、独占时长下界与权重匹配，限量缓存仅在本次回放有效。进度、就绪、队列、等待和完成时钟始终按当前图重新求解。各级共享静态结构，但独立求解服务时间与竞争。物理全展开或高并发下仍需核对内存峰值。

<!-- provenance: supernode-modeling/v1/6a59b538f5ef501d8e441336f7e18090 -->
