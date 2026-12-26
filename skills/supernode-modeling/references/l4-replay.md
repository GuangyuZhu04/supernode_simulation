# L4 多卡通信离散事件仿真

需要回答“哪张卡迟到、哪条通信在等信用、推迟归约能否让消费者更早启动”时，为 [training-fidelity](training-fidelity.md) 增加 `--l4-replay`。默认只展开独立窗口。按 GEMM 形状、融合算子和多流反馈联合运行，见[训练算子与整步反馈](training-operators.md)。只有显式指定 `step_feedback` 才按匹配工作量重新调度整步。

## 第一次运行

在仓库根目录使用 Python 3.11+ 和项目依赖。分别传入[基准清单](../../../examples/training_fidelity_multirank.yaml)和[逐卡窗口](../../../examples/l4_replay.yaml)。

```powershell
python -m supernode_sim training-fidelity examples/training_fidelity_multirank.yaml --levels L4 --l4-replay examples/l4_replay.yaml -o outputs/l4-demo
python scripts/compare_l4_replay.py -o outputs/l4-compare
```

1. 打开 `outputs/l4-demo/l4_replay/replay.html`，筛选 Rank 0，观察独立计算完成、两次 AllGather（AG）结束和 consumer 开始的时刻。再点端口查看不同服务等级（SL）的排队时间。
2. 将 `l4_replay/timeline.json` 导入 Perfetto。每卡有独立的执行与等待轨道，端口轨道按有向链路显示串行发送。上层目录的 `timeline.json` 仍为分级整步视图。
3. 查看 `outputs/l4-compare/report.md` 中的单因素对照。示例的 AG 和 ReduceScatter（RS）分片缩小至参考大小的 1/128，单步模型和调度均为合成假设。它只验证机制。

对应的 Python 接口接受路径或字典。只为选中的一个可行 L4 场景重放。清单包含多模型或多个卡数时，在窗口内用 `model` 与 `cards` 唯一定位，`cards` 是基准集群总卡数。省略 `--levels` 可以同时保留 L0–L4。仅列出 NPUSim 采集目标时不能附加窗口。

```python
from supernode_sim.training_fidelity import run_training_fidelity, write_fidelity_report

result = run_training_fidelity("examples/training_fidelity_multirank.yaml",
                               levels=["L4"], l4_replay="examples/l4_replay.yaml")
print(result["l4_replay"]["summary"])
write_fidelity_report(result, "outputs/l4-demo")
```

## 从训练过程构造输入

在 `source` 记录输入来源和假设。按依赖顺序列出 `operations`，每项对应一条集合通信或一段本地计算。仅实例化列出的 rank。若目标是原训练中的一个分片组，请保留组内真实顺序和各 rank 的域归属。不同组可以相交，不需要为无关卡补充事件。

| 字段 | 含义 |
|---|---|
| `name`、`kind`、`ranks`、`stream` | 名称唯一。逻辑 rank 为从零开始的编号。同卡同流按清单顺序执行，跨卡同名流不自动同步 |
| `after` | 本卡需要完成的前序操作名列表。每个前序必须包含当前操作的全部 rank。若仅某些 rank 需要额外前驱，将本地计算拆成不同名称的操作，并使用同卡同流顺序衔接 |
| `ready_us` | 各卡最早释放时间，相对窗口零点的微秒数，如 `{2: 40}`。它与其他前驱取较晚值，不能把 40 解读为在前序完成后再等 40 μs |
| `compute` | 用 `duration_us` 给独占下界，可用 `hbm_bytes` 指定读写总量。或用 `family` 和 `fraction` 同比例引用 L4 的算子服务时间和 HBM 字节。可用族为 dense_and_shared、causal_attention、routed_experts、adam。比例在 (0, 1] 内 |
| `allgather`、`reducescatter`、`allreduce` | `shard_bytes` 为每卡分片字节。前者为本地贡献，RS 为本地结果，AllReduce 为整张量除以参与卡数。按 ranks 顺序构建单环，分别运行 N−1、N−1、2(N−1) 轮。每卡每轮发送一份分片 |
| `alltoallv` | 按 ranks 顺序提供方阵 `matrix_bytes`。行是源，列是目标。对角线与零字节项不发包。单个非零项可表示单向传输 |
| `sl`、`arbitration` | 通信操作给非负 SL。窗口级 fifo 按到达先后服务，strict_priority 按较小 SL 优先，同级 FIFO。已开始发送的包束不抢占，同一时间的同级到达按确定性入队次序处理 |

每条消息按 `chunk_bytes` 分块。第一轮等发送方和接收方本地就绪。后续轮次中，发送方等待相同分块的上一轮收发完成，不等待整个组。不同分块可以流水。每个 rank 在自己的收发都完成后释放后续操作。示例中 producer → AG → consumer → AllToAllV → finish 构成闭环时序，RS 另走一条流。RS 的归约算术、计算核内的隐式搬运和真实库开销需另用计算操作或独立测量描述。

## 路径、流控与 HBM

**多通道与到达。** 环集合通信可在操作内给 `rings: [[0, 2, 4, 6], [0, 6, 4, 2]]`。每一条是全部组成员的排列。分片按整字节在环间均分，余数分给前面的通道，各通道独立推进分块，同一 rank 的全部收发完成才释放流。显式路径可加 `op` 与零起始 `channel` 覆盖指定环，缺省回退到操作路由、再到卡对路由。仅在拿到实际算法、通道顺序与端口映射后，才把该配置解释成现场拓扑。

从对齐后的设备时钟按通信组、阶段、序号导入每卡 `ready_us`，保留未观测参与者的假设。操作表 `group_ready_skew_s` 是本地前驱也已满足后的最晚与最早到达之差。消息表 `peer_gap_s` 只在首轮表示相邻接收端晚到，多个分块可重复观测同一个差值，不能累加。跨卡屏障用 `kind: barrier`。计算也可直接传入 `kernel`，窗口的 `kernels.csv` 给出分项服务。

**自动路径。** 按 `rank // su_size` 划分 SU。组内与跨组使用清单的 SU、SO 带宽乘效率，单向传播时延各取 RTT 的一半。每个方向的 `access_Bps` 默认取两域有效带宽之和。四跳模板为源接入、源叶上联、目标叶下联和目标接入。首尾接入在 SU、SO 间共享，其余端口按域分离。端口按方向独立，`leaf_size` 张连续卡共享叶端口，容量为该域每卡速率乘叶大小。叶大小须整除 SU 大小。一步一跳用有向直连，两跳用上联与下联，三跳及五跳以上增加叶间中间端口。路径模板无法推断真实 Clos 端口、ECMP 或集合通信通道。

**显式路径。** 有端口图时同时提供 `ports` 和 `routes`，逐个有向卡对指定按发送顺序经过的端口。相同端口名称表示同一条队列和预留池。相反方向应使用不同名称。可为某个操作指定 `op` 覆盖默认路径。必须覆盖所有实际发送对。下例可直接作为上述 8 卡基准的另一份窗口文件。

```yaml
source: {status: assumed, description: 两条单向传输竞争一个有向出口}
ports:
  shared: {domain: SO, rate_Bps: 1.0e+11, latency_us: 0.5, credit_flits: 64}
routes:
  - {src: 0, dst: 2, path: [shared]}
  - {src: 1, dst: 3, path: [shared]}
arbitration: strict_priority
operations:
  - {name: foreground, kind: alltoallv, ranks: [0, 2], stream: dispatch, sl: 1, matrix_bytes: [[0, 8192], [0, 0]]}
  - {name: background, kind: alltoallv, ranks: [1, 3], stream: prefetch, sl: 2, matrix_bytes: [[0, 8192], [0, 0]]}
```

端口独占速率以 B/s 给出，已包含效率。域取 `SU`、`SO`、`access`。缓存和信用参数默认继承基准清单的 `network`，可按端口用 `buffer_bytes`、`credit_flits`、`credit_return_us` 覆盖。任一域启用信用时共享接入也默认启用，显式设 `credit_flits: 0` 则只按缓存限流。

- 分块内按 `payload_bytes` 分包，每包加入 `header_bytes`。信用端口每包独立补齐到 `flit_bytes`。逐包或按包束存储转发，未把单消息探针的总服务时间再叠加到链路上。
- 开始发送时预留下游空间。信用端口的有效上限为缓存与信用字节数的较小值。下一跳发完，或最后一跳交付后，再等配置的信用归还延迟释放空间。未使用信用的端口在上述节点直接释放缓存。共享状态跨消息、跨操作保留，窗口结束以最后一次操作完成为准。端口不跳过放不下的队首包束。循环依赖无进展会报错。
- 一个方向同一时刻只串行化一个包束。付费资源包括每卡发送、接收、计算和 HBM。源端读一次有效载荷，目标端写一次，中间跳只计链路字节。计算独占时间与 HBM 下界同时约束，发生并发时按现有最大最小公平分配重新计算速率，保持输入工作量。
- 此窗口采用有限缓存及可选的信用反压。未启用信用的域不重放 L3 的 PFC/ECN 闭环。没有模拟丢包、重传、SL 私有缓存、实际厂商仲裁或逐 Flit 交换。硬件时钟与板卡实测仍需单独验证。

## 预算和结果

| 配置 | 默认值 | 作用 |
|---|---:|---|
| `chunk_bytes` | 1048576 | 集合通信每个分片的依赖粒度，改变这个值也可能改变尾包数 |
| `packets_per_event` | 1 | 同一分块内合并调度的包数。保留每包头和尾包补齐，整束需能放入经过的最小窗口 |
| `max_nodes` | 100000 | 编译前限制依赖图规模 |
| `bundle_policy` | fixed | 维持旧行为。精度分析推荐 guarded，另用 exact 检查逐包基准 |
| `max_bundle_loss` | 0.05 | credit_aware 或 guarded 使用的单流稳态速率损失筛选阈值 |
| `max_hop_events` | 200000 | 调度前限制所有包束经过的总跳数。原尺寸验证可显式提高至 8000000，超限直接报错 |
| `trace_limit` | 10000 | 只限制导出的逐跳记录，设 0 保留全部汇总和逐卡操作 |

`credit_aware` 在 `packets_per_event` 上限内选 2 的幂次宽度。对每跳按完整包的线字节数计算有效槽数，比较整束可预留量、当前和下一跳串行时间、传播与信用归还延迟。该检查只约束孤立流的理想服务。多流时，即使单流偏差小，整束排队也可能改变先后顺序。`guarded` 发现不同发送对、通道或通信流可能共用有向端口时，使整个窗口按单包仲裁，并记录 `guarded_ports`。`exact` 始终逐包，仍属于存储转发和 Flit 补齐模型。遇到预算限制时缩短窗口并保留关键背景流量，不静默放宽包束精度。

`l4_replay/result.json` 保存窗口配置与结果，`report.md` 给出汇总。全部 CSV 时长为秒，Trace 采用微秒。

- `operations.csv` 的 `local_ready_s` 为同流前序与输入释放的较晚值。到 `start_s` 的差是额外依赖等待。通信操作开始并不代表两端都已就绪。观察消费者时要确认其他前驱已完成。
- `messages.csv` 每条分块消息列出允许入队、首跳开始和最后交付时刻。`hops.csv` 展示逐跳等待、发送和交付，可按操作、源、目标、轮次、分块、包号和跳号关联。以 `trace_truncated` 判断是否完整。
- `ports.csv` 为各有向端口的忙时、最大积压、预留和阻塞。`port_sl.csv` 为每个端口的各 SL 工作量和等待。端口空闲、队首因缺信用无法发送的区间计入信用阻塞。它与排队时间重叠，不应加到步时。核对有效载荷守恒、端口预留不超过窗口和逐跳字节总量。
- 全量逐卡成本随操作、rank、分块、包数和同时活跃资源增加。大规模训练先选关键窗口，保留相关通信组及背景流量，逐包与合并调度交叉检查。窗口之外的队列和信用初态按空闲处理。

## 将通信主体回填到整步

用[算子清单](../../../examples/training_fidelity_operators.yaml)和[双环窗口](../../../examples/l4_replay_operators.yaml)检查到达差。保留 `l4_reference` 作为全步基线，查看 `l4_replay.step_feedback.calls[]` 和调整后的 `cases[].replay_feedback`。

```powershell
python -m supernode_sim training-fidelity examples/training_fidelity_operators.yaml --levels L4 --l4-replay examples/l4_replay_operators.yaml -o outputs/l4-body
```

默认 `step_feedback.mode: collective_body`。每次调用取有收发的参与者中最晚的本地开始时刻 `rendezvous_s`，到最后完成的差值为 `body_s`。对互不重叠的主体求和并乘 `repeats` 得到 `replacement_s`。覆盖量、SU/SO 字节、包数与逐跳字节取组内每卡均值，再乘次数。只替换对应比例的原服务并重新调度。稀疏 AllToAllV 中，零收发成员仍计入每卡均值，其释放时刻不约束其他卡。

逐卡查 `participants[]`。每张卡的 `rank_window_s` 可拆成三段时间之和。

- `early_inflight_s` 是汇合前与该卡相关的收发消息从 `first_tx_s` 到最后交付的区间并集，包括传播和途中排队。跨越汇合点的区间只取汇合前的部分。提前发送消息数看 `pre_rendezvous_messages`，统计不依赖 `trace_limit`。
- `wait_s` 是汇合前本卡窗口中未被上述消息覆盖的时间，可能含首跳排队。不能全算成慢卡造成的空等。
- `body_s` 是本卡窗口在汇合后的部分。异步操作在汇合前已结束时记零。全组取最长尾部，逐包回放仍依赖实际收发端点，未插入额外屏障。主体估计只适用于相近的到达与提前传输条件，改变依赖或端口时应重跑窗口。

示例中 rank 4 在 28 µs 到达，之前已有 6 条消息开始传输。rank 0 的 33.1641 µs 包含约 4.6651 µs 提前在途、21.5895 µs 未覆盖时间与 6.9096 µs 主体。将 `step_feedback.rank` 从 0 改成 4，均回填 6.9096 µs，覆盖 25%。复现历史选卡口径时显式设 `mode: rank_window`，此时用本卡完整窗口和本卡发送量，结果随采样卡变化。

<!-- provenance: supernode-modeling/v1/cc54e1f084735350ab3ffdd94e880c0b -->
