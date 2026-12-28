# 训练图的共享物理链路与分层集合通信

要判断两个通信组是否争用同一条上联，先把每个 rank 放到主机、机柜和平面，再按集合协议展开每轮的发送者和接收者。每条传输在源卡计发送与 HBM 读，在目标卡计接收与 HBM 写，沿途各有向端口共享容量。不同卡的计算仍然独立，控制队列与计算依赖由同一训练时钟推进。

## 从合成窗口复跑

使用[八卡物理放置](../../examples/training_dag_physical.yaml)、[单个训练块](../../examples/training_dag_synthetic.yaml)、[算子和设备清单](../../examples/training_dag_precision.yaml)及[通信分类](../../examples/training_dag_ports.yaml)。从仓库根目录执行以下命令。

```powershell
python skills/supernode-modeling/scripts/run_training_dag.py examples/training_dag_precision.yaml --graph examples/training_dag_synthetic.yaml --ports examples/training_dag_ports.yaml --schedule examples/training_dag_physical.yaml --levels L0 L1 L2 L3 L4 -o outputs/dag-physical
```

`--schedule` 中的 `physical` 只用于 `ranks.mode: full`，并要求提供 `--ports` 和启用 `protocols`、`buckets`。原端口文件保留操作类别与输出开关。物理路由接管全部通信的限速和传输阶段，`isolate` 应为 `none`，移除模拟通道的 `tx/rx` 掩码。省略 `physical` 仍可使用原有的代表卡或等价类调度。

图的 `rank` 可以选择任意主卡。通信组成员按图中顺序给出。非规则映射在 `ranks.communicators` 下为每一组列出全卡分区，每张卡在该组的分区中只出现一次。主卡对应的分区和 `graph.groups` 的顺序必须一致。只有明确要求全组初始同步的外部集合才加入 `sync_ops`。组内每人可用 `variants` 指定本地不同的计算配方。

## 路径与可用速率

| 参数 | 含义 |
|---|---|
| `placement` | 每个 rank 一项，`host/rack/plane` 为全局唯一的层级名称。一个主机属于一个机柜，一个机柜属于一个平面。若机柜与 SU 边界不同，逐卡给出 `su` 用于 SU/SO 分类和网络协议选择。 |
| `endpoint_Bps` | 每卡各方向的有效速率。省略时沿用图的端点上限，图也未给出时取 SU、SO 两路有效速率之和。 |
| `host_Bps/rack_Bps/plane_Bps` | 对应主机、机柜、平面在一个方向上的共享总带宽。每跨一层，依次占用发送侧上联和接收侧下联。只需提供实际路径穿过的层级。速率按 B/s，已经包含利用率与收敛比。 |
| `capacity_overrides` | 单独覆盖某个有向资源，如 `{plane.p0.tx: 1.0e+11, host.h2.rx: 8.0e+10}`。未经过这些端口的方向不受约束。 |
| `intra_host_us/intra_rack_us/intra_plane_us/inter_plane_us` | 按最近共同层级选择一项端到端单向传播时间，不叠加。省略时用对应域 RTT 的一半。 |
| `links/routes` | 自定义内部链路以同名共享串行器。每条路径按方向列出，中间节点可表示 NIC、叶交换机、Spine 或平面互联。显式路径内的每条链路各计一次单向传播，自动保留两个端点，自动布局中的中间上联全部由该路径替换。 |

例如 `0→2`、`1→3` 两条发送共享一个出口，反向接收走另一条路。将下列内容放入 `physical`，保留其余原配置。查找顺序为操作与通道指定路径、操作指定路径、卡对路径、自动路径。若只信任实测路由，启用 `strict_routes: true`，此时每个实际发送方向都必须有显式路径。

```yaml
links:
  h0_to_spine: {rate_Bps: 1.0e+11, latency_us: 0.5}
  spine_to_h1: {rate_Bps: 1.6e+11, latency_us: 0.5}
routes:
  - {src: 0, dst: 2, path: [h0_to_spine, spine_to_h1]}
  - {src: 1, dst: 3, path: [h0_to_spine, spine_to_h1]}
```

核对 `unused_routes`、`unused_links` 和 `unused_overrides`。反向路径应使用另一组名称，除非物理硬件确实共享半双工串行器。

## 集合通信的轮次和字节

`collectives` 以图中的 `op` 为键。给定大小为 n 的通信组，图中每桶的 B 沿用平均每卡向外发送的有效载荷。对 AG、RS、广播，张量为 B × n / (n−1)。AllReduce 的 B 已含归约和分发，两阶段分别处理大小为 B × n / [2(n−1)] 的张量。均摊数可为小数，真正的整数分片可按原始数据核实。

- `auto` 优先采用配方中的显式算法。二幂组的小张量使用递归交换，阈值 `recursive_threshold_bytes` 默认 1 MiB。较大的 AG、RS、AR 使用环。广播默认二叉树。P2P 和 AllToAllV 为直接交换。
- `ring` 按 `order` 指定完整的物理 rank 序；同一操作用于多个组时，在每个组中过滤得到自己的顺序。多环用 `rings` 给出每通道排列，整数分片的余数逐通道分配。每个环只发自己的份额。通道索引从 0 开始，可以在路由中设置 `op` 和 `channel`。
- `recursive` 按组内位置选择 XOR 伙伴，RS 先发大块，AG 反向执行。要求组大小为二幂。
- `hierarchical` 默认从主机到机柜再到平面，最后跨平面。RS 每层先分片，相同本地序号的参与者再组成外层独立环，AG 按相反顺序拼回。单元素层自动跳过。`levels` 可选有序子集。分层分片要求每层等宽，机柜占用不均时改用实际子组、平坦环或显式树。
- `tree` 支持广播和 AR。按顺序构造二叉树，`root` 指定物理根卡，省略时取首卡。AR 先沿树向上汇聚，再向下分发。分层广播选择各层的首卡做领头卡，自上向下逐层发送，允许各层大小不齐。叶子不承担虚构的平均发送量。
- `direct` 的 P2P 表示同一有序组内每卡向相邻卡发送一次。`shift: -1` 选择前一张，缺省为后一张。AllToAllV 在缺少流量矩阵时按组内非自身对端均分。已知不均衡路由时，给 `matrices` 填每个桶的完整发送字节矩阵，行与列均使用通信组原始顺序。对角为 0，允许空行。每桶矩阵总和须为 n × B。如果配方含 `peer_bytes`，主卡发送行必须相同。单卡向量无法推断三卡以上的所有接收量。示例中的 CPIn 在两卡组分别发送 327680 和 196608 B，平均仍是 262144 B。
- `weight` 默认 1。先按普通最大最小公平规则分配，只有同一饱和物理端口上的传输权重不同时，才对这些传输重分配剩余容量。保持这一时段内计算和其他不参与该竞争的操作份额，单纯 HBM 争用时网络权重无效。权重不能直接解释为现场的 SL 编号或严格优先级，需有仲裁证据才能映射。

每个桶保留原图的一次提交。一次调用内部每个阶段等所有该轮发送完成后进入下一轮，最后一轮结束才释放各卡的流。未显式要求初始汇合时允许首轮提前发出。默认每个有向发送按一条消息计包，L0 仅计算容量下界，L1 计有效载荷与传播，L2 加入包头和尾包，L3、L4 使用单路径拥塞或信用探针和真实路径上的共享速率。每阶段先等待本轮最大传播与填充，等待期间不占用链路或 HBM。额外 HCCL 命令按物理协议轮数重新计算。

## 查看结果

1. `summary.json` 的 `physical` 给出全卡发送量 `payload_bytes`、端到端线字节 `wire_bytes` 和逐链路字节 `link_bytes`。跨主机、机柜、平面的计数有包含关系，不能相加。`transport` 按操作聚合。`resource_bounds_s` 按物理端口给出独占需求。主卡的 SU、SO 发送量按真实对端核算。
2. `rank_traffic.csv` 每卡核对收发。全卡发送等于接收。通信 HBM 为源端读加目的端写，全卡合计为 2 × 有效载荷，包头和中转不再计入 HBM。`rank_legs.csv` 按 `src/dst/channel/stage/step` 回查每条传输。主卡事件表的 `received_bytes` 单列本卡接收。
3. `rank_events.csv` 的 `phase_wait_s` 统计本卡本轮发完后等待其他参与者的时间，包含接收者等待。它与启动前的 `rendezvous_wait_s` 及本地传输争用 `contention_s` 分开。不能把多卡等待之和当全局步时。沿 `mgraph_path.csv` 查看关键发送者。
4. 物理模式的 `ports/ports.csv` 与 `ports/port_audit.json` 统计全卡。按 `port:physical.*` 检查速率积分、容量和共享饱和时间，跨卡同族窗口仍可交叠。比较主卡活动时查看 `events.csv`，全局结束时间另见 `global_step_s`。

## 等载荷对照

在示例的 L4 只改两个稠密操作的 `algorithm`、`order` 或单个有向容量，其余配置保持不变。下表均为合成结果，全卡有效载荷均为 41,308,672 B。控制命令数随实际算法轮次变化。

| 条件 | 跨平面有效载荷 B | 全局结束 µs | 平面 p0 的 TX 饱和 µs |
|---|---:|---:|---:|
| 示例的分层 AG 和 RS | 8,859,648 | 198.338 | 23.542 |
| 两者改用自然顺序环 | 10,195,968 | 313.232 | 27.098 |
| 两者改为环序 0、4、1、5、2、6、3、7 | 19,550,208 | 337.246 | 51.988 |
| 保持原分层，只将 plane.p0.tx 限至 100 GB/s | 8,859,648 | 216.156 | 47.084 |

建议从与现场一致的 4、8、32 卡关键窗口开始。确认物理放置、发送矩阵、环与算法、空闲和同向竞争结果，再扩大到整步。`ranks.max_events` 限制全卡事件，`physical.max_legs` 和 `ranks.max_legs` 限制传输展开，`physical.max_stage_slots` 限制各组成员数乘轮次的总量。估算大组平坦环前，先按组大小 n 检查单通道 AR 的 2n(n−1) 条发送。组内各卡阶段相互等待的假设会放大异步流水中的尾部影响。

该模型按整个有向路径同时占用资源，未逐包模拟不同跳的排队、动态改路和交换机真实队列。已知具体信用、端口级仲裁或首末包时序时，另用[显式多卡窗口](../../skills/supernode-modeling/references/l4-replay.md)复核。由实测时长吸收未知物理等待会掩盖这些限制。


<!-- provenance: supernode-modeling/v1/ec94c86babf75bcea4336948c2597ee5 -->
