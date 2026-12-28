# 预训练故障、恢复与工期

先查[故障类型、模式支持范围和恢复动作速查表](../../../docs/training/training-fault-recovery.md)。已有完整模型和拓扑时用原生仿真，需要逐流、逐桶或同代副本明细时开启算子级恢复。已有集群步时、需要多策略对照时用独立研究。

以完成 `dataset_tokens × epochs` 个有效 token 的墙钟时间比较方案。每个优化步结束后进度才可提交，最后一步向上取整，净吞吐的分子只计目标预算内的 token。两次外部事件之间可批量推进优化步和完整检查点周期。

**故障恢复时延**在按步和算子级仿真中自动拆分。逐事件核对 `recovery_total_s = control_plane_s + data_plane_s − recovery_overlap_s`，另报全停、首次提交与满吞吐。控制面计到必要的控制动作就绪，数据面计状态加载、在途续传、梯度桶重试或局部补算。整步重放单列。[各动作的终点、六篇论文的适用边界与独立调参](recovery-latency.md)

## 运行入口

```powershell
python -m supernode_sim validate examples/training_reliability_atlas950.yaml
python -m supernode_sim simulate examples/training_reliability_atlas950.yaml -o outputs/reliability/atlas950
python -m supernode_sim simulate examples/training_reliability_operators.yaml -o outputs/operator-recovery
python -m supernode_sim simulate examples/training_reliability_control.yaml -o outputs/control-plane/native
python -m supernode_sim simulate examples/training_reliability_hccl950.yaml -o outputs/hccl950/rank_table_snapshot
python -m supernode_sim simulate examples/training_reliability_reroute.yaml -o outputs/reroute
python -m supernode_sim training-reliability examples/training_reliability_control_scaling.yaml -o outputs/control-plane/scaling
python -m supernode_sim simulate examples/training_reliability_buckets.yaml -o outputs/buckets
python -m supernode_sim simulate examples/training_reliability_hsdp_peer.yaml -o outputs/replica-study/hsdp_peer
python -m supernode_sim simulate examples/training_reliability_experts.yaml -o outputs/replica-study/experts
python -m supernode_sim training-reliability examples/training_reliability_planes.yaml -o outputs/recovery-planes/paired
python -m supernode_sim training-reliability examples/training_reliability_scaling.yaml -o outputs/reliability/scaling
python -m supernode_sim training-reliability examples/training_reliability_ft_hsdp.yaml -o outputs/reliability/ft_hsdp
python -m supernode_sim training-reliability examples/training_reliability_hsdp_batch.yaml -o outputs/reliability/hsdp_batch
python -m supernode_sim training-reliability examples/training_reliability_tiered.yaml -o outputs/reliability/tiered
python -m supernode_sim training-reliability examples/training_reliability_sdc.yaml -o outputs/reliability/sdc
```

- 原生场景在 `workload.training.pretrain.reliability` 填故障试验。健康步时、每步有效 token、并行组和链路直接来自当前配置。预留备卡时 `hardware.npu_count` 表示参与计算的卡，每个 SU 末尾另计预留位置。Web 可选“预训练故障 · Atlas 950 保护端口降速与掉卡”预设，或在高级 JSON 中编辑。[原生配置](../../../examples/training_reliability_atlas950.yaml)
- 规模研究的 `clusters` 填装机卡数、物理 SU 大小、每主机卡数、完整副本卡数、每副本每步 token、该规模的步时与来源。热备从装机预算中扣除，剩余位置按物理顺序组成完整副本。按部署的外层 DP 成员和 batch 约束选隔离策略。该入口使用给定的健康步时；要定位慢卡或链路降速在关键路径上的影响，使用原生训练图。规模示例的步时、故障率与维修时长均为假设。[规模配置](../../../examples/training_reliability_scaling.yaml)

## 算子级故障恢复

原生 `simulate` 在 `workload.training.pretrain.reliability` 下加 `operator_recovery: {}` 开启。省略该项沿用平均步时模型。独立 `training-reliability` 和弱扩展研究没有逐算子训练图，仍用给定步时。Web 输入页可加载“预训练故障 · 算子级掉卡恢复与短时链路降速”预设。

[四卡完整示例](../../../examples/training_reliability_operators.yaml)的核心配置如下。物理卡编号从零开始，该例有两台主机，每台两卡。所有时间输入均为秒。

```yaml
operator_recovery: {max_trace_events: 20000}
horizon_s: 0.01
checkpoint_interval_steps: 2
policy:
  mode: tiered
  actions:
    card_loss: {kind: process_restart, replacement: in_place, restart_s: 0.000030, rebuild_s: 0.000040}
faults:
  card_loss: {scope: card, detect_s: 0.000010, repair_s: 0.000020}
  slow_port: {scope: link, resources: [cpu0.nic.tx, cpu0.nic.rx], bandwidth_fraction: 0.5, repair_s: 0.000020}
trace:
  - {at_s: 0.000030, fault: card_loss, target: 2}
  - {at_s: 0.001640, fault: slow_port}
```

### 故障窗口如何执行

- **未改变的区间**按可重复的单个优化步推进，连续的完整检查点周期批量计算。若 `training_steps` 大于 1，健康基准导出仍保留原图，故障日历单独编译一个优化步并重复使用。每步的路由、样本形状和并行布局假定相同。
- **步内降速**按绝对时间把 `compute` 和 `link` 注入计算、训练通信或快照搬运事件。多个事件同时限制同一资源时取最低容量比例。每次带宽或争用变化都重新分配服务率。两次同样长的限速可能分别落在启动阶段和传输阶段，产生不同的额外时延。使用 `faults` 和 `trace` 表达时间变化，勿与 `hardware.bandwidth_schedules` 混用。
- **硬故障**按注入时刻停止未提交步。已完成事件全计，尚在启动的传输只计时间，已开始服务的算子与通信按实际进度累计 FLOP 和字节。采用连续服务模型，输出可含小数字节。前后同时发生的操作按依赖、计算槽和共享资源调度，事件时长不能直接相加。公开 API `supernode_sim.engine.simulate(graph, stop_at_s=t)` 可单独复核截点，未完工返回 `interrupted`。被截断事件的 `work` 已乘进度，`metadata` 保留原计划量。
- **状态准备**支持 `global_restart` 和不使用备卡的 `tiered`。后者可用 `step_retry`、原地 `process_restart`、`global_maintenance`。驻留重试直接回到步起点。读 Host 时，若幸存者与最新完整快照同代，可仅加载受损卡。若已越过检查点、正在写下一代或进行全局恢复，按策略回退并加载全组。检测、启动和建链可用固定时长或[控制面模型](control-plane.md)。设备维修按日历独立推进。再次中断重跑时按新截点重新核算。
- **状态大小与带宽**默认由每卡 HBM 初始分配中的权重、量化元数据、主权重、优化器状态和相应分片对齐量推导，不含梯度、工作区和数据游标。可用 `host_checkpoint` 手工指定等长分片与带宽上限，优化器卸载时必须手工指定需要跨 Host 链路的状态。读写逐卡经过本机 H2D/D2H 路径，竞争共享端口、Host DRAM 和 HBM，手工带宽与物理路径同时限速。不要再填非零 `checkpoint_write_s` 或 `restore_s`。默认起始代已就绪，假设 Host 状态存活、容量足够，数据与随机数游标能恢复。

训练状态仍以完整优化步作为一致性边界。算子精度取决于训练图，可用 [kernel_traces](operator-traces.md) 进一步细分。该模式支持下文的传输级恢复、DP 梯度桶局部重试、同代副本迁移与指定 MoE 前向分区补算。暂不支持任意计算子图重算、跨机读取 Host 快照、永久换备或弹性副本隔离、静默损坏和 Host 快照丢失。后三类策略可沿用下文按步估时配置。

### 查看输出

| 文件或字段 | 如何核对 |
|---|---|
| `report.md`、Web 训练结果 | 首条试验前 10 次故障的控制面、数据面、重叠、恢复总时延、可继续训练和首次提交。算子级另列阶段工作量、相同保存周期的基准工期及工期增量 |
| `training_recovery_events.csv`、`cases[0].operator_recovery.events` | 首条试验的恢复相关事件，按时间排序，含中断标记、进度、起止时间、源宿、路径和实际工作量。保留前 `max_trace_events` 行，默认 20,000，设 0 可只要汇总。核对 `event_count` 与 `truncated`。普通健康步不逐条展开，`events.csv` 仍为原训练图 |
| `training_reliability.json` 的 `cases[0].trials[i].operator_recovery` | 每次试验的 `by_phase`、`observed_work`、`extra_work`、`baseline_wall_s`、`extra_wall_s`。明细截断不影响汇总。观察期未完成时，工期增量为 `null`，仅统计窗口内消耗 |
| `cases[0].checkpoint_profile` | `shard_source`、逐卡 `shard_bytes` 和一代 `snapshot_bytes`。未配置保存或读取该方向时，对应的全组时长为 `null` |

CSV 中 `trial` 从 0 开始，`incident` 对应首条试验故障列表中从 1 开始的序号，例行保存为空。`step` 是逻辑步号，加载记录指向恢复代（0 为初始代），`attempt` 区分同一步的多次执行。时间均为秒。网络发送按 SU/SO 发送端统计，网络逐跳为每条经过的 SU/SO 链路字节之和，H2D/D2H 另列。HBM 与 Host DRAM 是端点读写量，各列不可加成一个流量值。

- `extra_work` 计入中断作废的步内工作 `discarded`、丢失的完整步 `rolled_back`、失败的保存 `aborted_checkpoint` 和状态加载 `restore`。再次回滚的重放步只归入 `rolled_back`。成功的整步重放 `replay` 计入保留的训练工作，避免把同一次有效更新算两遍。
- `observed_work` 包含正常训练、例行保存 `checkpoint`、受降速影响的步 `disrupted`、窗口末未完成的训练工作 `incomplete` 及硬故障额外消耗。窗口内未完成的保存仍按实际写入量计入 `checkpoint`。工期增量含控制阶段和降速带来的时间损失。

**示例核对。** 第 30 μs 物理卡 2 掉线，首轮 GQA 的 4 条 ReduceScatter 各传完约 31.71%，已发送合计 5,195.03 B。控制阶段合计 100 μs，`cpu1 → npu2` 加载 719,488 B 用时 15.23 μs，故障后约 831.74 μs 首次提交。随后一次 20 μs 的网卡半速增加 10 μs。四步共完成 512 个 token，含保存的健康工期 2,894.51 μs，实际仿真工期 3,049.74 μs，额外 155.23 μs。这是便于观察的合成示例，控制阶段刻意缩短，不能作为真实集群的恢复参数。

## 集合通信分块重传与改道

[双路径四卡配置](../../../examples/training_reliability_reroute.yaml)在第一轮 TP AllReduce 的 ReduceScatter 期间注入物理链路故障。Web 输入页也可选“预训练故障 · 集合通信分块重传与备路切换”。在原生 `operator_recovery` 下配置 `faults.<名称>.reroute`，未配置的链路仍按原路降速。

```yaml
faults:
  primary_loss:
    scope: link
    resources: ['link:p02']
    bandwidth_fraction: 0.05
    detect_s: 0
    repair_s: 0.001
    reroute:
      chunk_bytes: 1024
      switch_s: 0.000002
      routes: {'npu0->npu2': [r0, r2]}
trace:
  - {fault: primary_loss, at_s: 0.000030}
```

1. **选择受损路径。** 使用 `hardware.topology: explicit`，在 `explicit_links` 中声明主备有向边。`resources` 填物理带宽资源名，`routes` 按物理源宿映射到连续的边 ID。例中 `p02` 从卡 0 直达卡 2，`r0`、`r2` 经中继绕行。备路须覆盖受影响的所有端点对，保持原 SU 或 SO 域，不能形成环路或再次经过配置改道的故障资源。同一传输只能匹配一个改道策略。可用 CLI `validate` 检查路径与实际训练图。
2. **定位切换点。** 剩余带宽比例大于零时，告警前原路继续按受限带宽传输，检出时切换。比例为零表示完全断链，只允许同时提供备路。断链时立即停止主路服务。两种情形均需等待检测及告警派发，之后再等 `switch_s` 才能使用备路，随后支付备路启动时延。无关流与计算继续推进，切换等待不一定全部暴露在步时上。
3. **只补未确认部分。** 设消息为 S 字节，中断时已发 P 字节，每 C 字节确认一次。已完成消息直接提交。对在途消息，确认前缀 `A = floor(P/C) × C`，备路从 A 发到 S，完整续传重复 `P − A` 字节。若再次中断或观测窗口先结束，只计实际传出的重复部分。原发送的通信槽、缓冲和依赖保留至续传完成，后继只触发一次。修复后新流回主路，已选择备路的消息在备路上完成。
4. **明确模型假设。** 确认粒度是传输进度的抽象。假定接收端可识别已确认前缀，重复数据不会二次累加。未模拟逐包 ACK、超时抖动、分块元数据或数值正确性。备路按输入指定，集合通信算法、成员和轮次不变。控制参数需用目标设备实测校准。

### 如何核对流量和时延

在 `training_recovery_events.csv` 按 `attempt`、`step` 和 `event` 关联同一次逻辑发送。`primary` 为中断的原路段，`retry` 为同一消息的备路续传，`alternate` 为直接使用备路的新流。看 `acknowledged_bytes`、`payload_offset_bytes`、`retransmitted_bytes` 和 `reroute_wait_s` 可还原切换过程。每段的 `progress` 相对于该段计划量。

`trials[i].operator_recovery.network_recovery` 给出备路流数、发送量、其中的重复字节，以及各有向边的累计 `link_bytes`。备路发送量已经包含重复字节。对最终保留的训练步，`retained_work_delta` 表示实际工作量减健康步工作量，改走更短路径时逐跳差值可为负。若重传所在步后来作废或回滚，该次实际工作量只计入 `extra_work`。不要再把重传字节叠加到 `observed_work`。

在仓库根目录运行 `python -m docs.examples.compare_link_recovery`，查看 `outputs/reroute/comparison.csv`。[对照脚本](../../../docs/examples/compare_link_recovery.py)检查四种带故障方案的 `trace_sha256` 相同。示例中主路带宽剩 5%，第 30 μs 检出，切换耗时 2 μs。各方案均提交 128 个 token，执行 61,462,016 FLOP。

| 策略 | 步时 μs | 备路发送 B | 其中重复 B | 全机逐跳 B |
|---|---:|---:|---:|---:|
| 健康对照 | 716.68 | 0 | 0 | 544,256 |
| 原路降速 | 1,460.12 | 0 | 0 | 544,256 |
| 备路重发整条消息 | 725.67 | 33,280 | 1,298.76 | 578,834.76 |
| 按 1 KiB 确认 | 716.68 | 32,256 | 274.76 | 576,786.76 |
| 按 256 B 确认 | 716.68 | 32,000 | 18.76 | 576,274.76 |

按 1 KiB 确认时，首条 4,096 B 消息已发 1,298.76 B，备路续传 3,072 B。其余 11 条发送直接走备路。两跳带来额外链路流量，同轮的其他流仍在执行，切换和续传没有延长整步。该结果只适用于此合成拓扑和时序，不能据此断定分块越小越好。

## DP 梯度桶局部重试

[双层四卡示例](../../../examples/training_reliability_buckets.yaml)模拟一次瞬态通信故障。物理卡 0 所在的梯度归约失败，设备、进程、通信组成员、权重、优化器与本地 HBM 快照均存活。**掉卡、成员变化或快照损坏不适用这条路径**。物理卡不可用时选择 `process_restart` 或完整重启。这里只模拟重试需要的资源和依赖，未执行梯度数值验证。

在原生预训练的 `workload.training.pretrain.reliability` 下配置，也可在 Web 输入页选择“预训练故障 · DP 梯度桶局部恢复与反向计算重叠”。

```yaml
horizon_s: 0.01
operator_recovery: {max_trace_events: 20000}
faults:
  glitch: {scope: card, detect_s: 0.0000005, repair_s: 0.000001}
policy:
  mode: tiered
  actions:
    glitch: {kind: gradient_bucket_retry, rebuild_s: 0.0000005}
trace:
  - {fault: glitch, target: 0, at_s: 0.0000323}
```

### 保护和恢复顺序

1. **保留原始梯度。** 以训练图中每次扁平 DP 副本环形 AllReduce 为一个桶，按调用、层、微批与物理通信组区分。FSDP 先完成分片组内 ReduceScatter，再保护对应的副本归约输入。TP 激活通信、分层 DP 和带独立集合通信校准计时器的桶不在此模型中。没有可保护的梯度桶时校验报错。
2. **每步承担保护开销。** 配置该动作就会对每个适用桶、每个成员保留归约前的 HBM 快照。大小为该 rank 的梯度输入 S，复制占用 S 字节空间，产生 S 字节读取和 S 字节写入。全组快照就绪后开始归约，所有末轮消息完成后只提交一次并释放快照。仿真同时检查 HBM 容量和带宽竞争。
3. **故障命中正在归约的桶。** 从该组首次发送已启动到最后一条发送完成之前，包含轮间等待，按物理卡定位唯一的活跃桶。已经完成的发送和正在服务的部分按实际字节计入作废量，尚未发起的旧轮次取消。仅该桶等待检测、修复与通信重建，再由各成员恢复原始输入，重跑完整 ReduceScatter 和 AllGather。无依赖的计算和其他组按原图继续，仍会与恢复任务争用资源。
4. **再次失败或未命中。** 重试时再次命中同一归约，沿用首次快照并递增代号。刚好在首发准入前、末轮完成时、快照复制、恢复等待或读回期间等无法唯一命中时，按驻留状态 `step_retry` 重跑整步，`rebuild_s` 作为回退控制耗时。在 `first_trial_incidents` 查看 `effect` 和 `fallback_reason`。局部成功只发布该桶结果，全步仍须等全部梯度和优化器更新结束才提交 token。

### 结果如何读

| 观察内容 | 字段与计量 |
|---|---|
| 正常开销 | `trials[i].operator_recovery.bucket_recovery` 下的 `unprotected_step_s`、`protected_step_s`、`snapshot_bytes_per_step`、`peak_snapshot_bytes_per_rank`。前两者为单步对照，后两者分别为每步全机快照逻辑量和观察期单卡峰值快照空间。故障日历的 `baseline_wall_s` 含快照，普通 `events.csv` 仍保留未加保护的训练图 |
| 实际尝试 | `retry_count`、`fallback_count`、`committed_retries` 分别为局部重试次数、回退整步次数、实际完成重试的桶数。后来发生整步回滚时，已发生的桶提交仍保留计数 |
| 流量 | `snapshot_bytes` 和 `restore_bytes` 按实际复制进度计。失败归约发送量 `aborted_payload_bytes` 和重新归约发送量 `retry_payload_bytes` 在重复故障时可能重合。保留步的 `retained_work_delta` 只计作废归约及恢复复制，后续被丢弃的步改计入 `extra_work`。可与网络改道一起使用 |
| 时延 | `bucket_restored_at_s` 为所有成员读回快照的时刻，`bucket_commit_at_s` 为这一代归约成功的时刻，`first_commit_at_s` 为首次成功提交优化步的时刻。减去 `at_s` 得到相对故障的延迟。未观察到的里程碑为 `null`。局部处理窗口与受影响卡计算区间的交集取墙钟并集得到 `overlap_compute_s`，含控制等待 |
| 事件 | `training_recovery_events.csv` 的 `gradient_bucket`、`bucket_generation`、`bucket_stage` 标识桶、代号和阶段。过滤 `snapshot / reduce / aborted / wait / restore / retry / commit`，可区分例行保护、正常归约、作废、控制、恢复、重新归约和发布。阶段汇总的 `bucket_retry` 是含局部重试的完整步 |

运行 `python -m docs.examples.compare_bucket_recovery`。该[对照脚本](../../../docs/examples/compare_bucket_recovery.py)在同一 token 预算下生成 `outputs/buckets/comparison.csv` 和 `comparison.svg`。四条含故障的轨迹校验同一哈希，整步重跑与局部重试均计 2 μs 控制时间。无故障且开启梯度重叠时，普通步为 45.109 μs，保护步为 45.207 μs。以下是同一合成算例第 32.3 μs 故障时的结果。

| 梯度同步与反向重叠 | 恢复策略 | 开步至提交 μs | 故障至提交 μs | 全机网络发送 B |
|---|---|---:|---:|---:|
| 开 | 整步重跑 | 79.409 | 47.109 | 2,207,522.30 |
| 开 | 梯度桶重试 | 52.349 | 20.049 | 2,168,464.50 |
| 关 | 整步重跑 | 87.503 | 55.203 | 2,207,522.30 |
| 关 | 梯度桶重试 | 60.721 | 28.421 | 2,170,282.84 |

开启重叠时，第 1 层归约出错，第 0 层反向继续。局部恢复期间有 3.045 μs 与计算并行，其中物理卡 0 的 GQA 与重新归约并行约 0.751 μs。该桶重新发送 837,888 B。健康步本就需要归约一次，因此保留步实际多发的是失败前已发的 493,456.50 B。单次命中节省的时间不能直接外推到长周期收益，还要扣除每个正常步的快照成本，并按实测命中率和时延校准。

## HSDP 副本迁移与 MoE 专家分区补算

[八卡样例](../../../examples/training_reliability_hsdp_peer.yaml)研究中断后从哪里恢复训练状态。[四卡样例](../../../examples/training_reliability_experts.yaml)研究能否保留已经完成的计算。两者可以从 Web 预设加载，也可在原生预训练的 `workload.training.pretrain.reliability` 下配置。

```yaml
horizon_s: 0.01
operator_recovery: {max_trace_events: 20000}
faults:
  loss: {scope: card, detect_s: 0.0000002, repair_s: 0.000001}
policy:
  mode: tiered
  actions:
    loss:
      kind: replica_restart
      restart_s: 0.0000005
      rebuild_s: 0.0000005
      # 仅在符合下文条件的 MoE 上开启以下两项
      # expert_replay: true
      # expert_layers: [0]
trace:
  - {at_s: 0.000260, fault: loss, target: 0}
```

### 从同代副本恢复物理卡

假设故障卡丢失 HBM 状态，经过检测、修复、重启和建链后，原物理位置可重新工作。训练成员数与批量保持不变。优化器状态须驻留 NPU。支持用 `link`、`compute` 注入阶段性降速，当前不能与 `reroute` 组合。可用心跳、调度并发和实际通信组推导控制时序，物理维修取输入时间。迁移和补算用训练拓扑、共享端口、HBM 与计算流调度。

1. **分别确定稠密状态和专家状态的来源。** 显式 HSDP 以各自的 `replica_groups` 找同一分片位置的副本。分片组 `shard_groups` 内的成员通常保存互补分片。检查物理放置、张量成员、精度、分片位置和字节数，排除本次失效的卡。优先同机、同 SU，再按物理编号选可达来源。迁移包含权重、量化附加量、主权重及优化器状态，排除梯度和临时工作区。
2. **迁移后重跑未提交步。** 默认 `expert_replay: false`。两类分片从各自的源卡同时迁移，按每条真实路径消耗带宽。已成功提交的步无需回到旧检查点。保存中断后重写快照，观察窗口结束时只计已经执行的服务。若同刻多张卡都请求副本重启，先排除全部目标卡，统一等待维修和建链，再并发迁移。一次共同恢复只记一次工作量，其他根因通过 `shared_recovery_with` 引用首条记录。
3. **无法确认状态一致时回退。** 任一类缺少完整副本或可达路径时放弃整份副本计划，改从本机 Host 读最近写完的快照。若幸存者已越过该代，或优化器已开始更新，需全组读同一代。新掉卡打断迁移或专家恢复时，已消耗的字节保留，未完成的重入不记成功，保守转入整组恢复。用 `fallback_reason` 区分来源缺失、更新中断和重叠故障。假定此前配置的 Host 检查点或初始代存活。

### 仅补算受损专家分区

可选 `expert_replay: true` 保护独立并行网格中的原生 `moe_routed` 前向核。`expert_layers` 为从零开始的层号，省略时保护所有 MoE 层。多种动作共用一张保护图，例行镜像覆盖所选层的并集。当前要求 PP、梯度累积次数、专家 TP、FSDP 分片度均为 1，EP 大于 1。暂不支持预取、激活检查点、优化器卸载或已被拆分的专家核。每个 rank 的专家分区可包含多个专家，计算量按训练图的路由负载建模，不推断真实逐 token 的专家 ID。

- **保护窗口。** 所选层的 dispatch 全部完成后，每卡把当前专家输入缓冲（含本地部分）及本步仍需保留的激活镜像到持有相同专家的健康副本。镜像占用接收卡 HBM。全层镜像就绪后才启动受保护的 routed 前向计算。所有同层分区都完成后释放镜像并进入 combine。健康工期包含这两处同步和镜像传输。
- **中途掉卡。** 仅当故障命中该卡受保护的在途 routed 计算，且对应的输入镜像与同代专家副本有效，才保留其他分区成果。已执行的失败前缀作废，副本在告警后利用其计算流从头补算此分区。待目标卡可接收数据后，稠密状态、专家状态和上下文回传竞争资源。回传包括原激活、复用专家输入缓冲的输出以及反向计算所需的新激活。全部到齐才重新入组。重映射只持续本次补算，不永久改变后续路由。
- **未命中。** 故障落在镜像过程中、未选层、归并或反向阶段等位置时，优先按同代副本迁移和整步重跑处理。多卡同时掉线不做局部补算。该模型假设能够恢复随机数、数据游标等控制状态，采用事件和资源核算，未执行张量数值校验。

### 结果和比较口径

查看 `training_reliability.json` 中首条试验的 `first_trial_incidents`，`donors` 标记物理源卡。区分补算完成 `expert_done_at_s`、持久状态就绪 `state_loaded_at_s`、激活也就绪的重入时刻 `rejoined_at_s`、优化步首次提交 `first_commit_at_s`。零全局停顿只表示没有挂起整个日历，等待重入仍可能拉长关键路径。

`training_recovery_events.csv` 按 `replica_stage` 查看 `expert_mirror`、`expert_aborted`、`expert_recompute`、`state_copy`、`expert_return` 和 `rejoin`。其中 `rank` 为被保护卡，`execution_rank` 为实际计算卡，`expert_partition` 为 EP 组内位置，`expert_count` 为该位置的专家数。`state_family` 区分稠密和专家状态，`weight_bytes` 与 `optimizer_bytes` 按内容拆分同一批传输。在途分片以连续服务进度按比例分摊。

`trials[i].operator_recovery.replica_recovery` 统计镜像、分片和上下文。成功保留步的 `retained_work_delta` 计入作废计算前缀、状态迁移和上下文回传。补算一次完整分区替代健康步原本的一次执行。独立迁移的 `replica_restore` 和整步损失归入 `extra_work`，避免重复计费。

运行 `python -m docs.examples.compare_replica_recovery`，从 [对照脚本](../../../docs/examples/compare_replica_recovery.py) 得到 `outputs/replica-study/comparison.csv` 和 `comparison.svg`。同一算例内固定物理故障轨迹和 token 目标。CSV 的 `extra_wall_us` 相对无保护健康作业，包含常态开销。JSON 的 `extra_wall_s` 相对启用同等保护的健康作业。两个模型均为合成假设。

| 场景 | 健康工期 μs | Host 重启 μs | 同代迁移并重跑 μs | 局部补算 μs |
|---|---:|---:|---:|---:|
| 八卡 HSDP，128 token | 501.01 | 767.54 | 533.45 | 不启用 |
| 四卡 MoE，4,096 token | 56.11 | 137.56 | 104.62 | 仅保护第 0 层 122.13，全层 181.83 |

八卡中，卡 0 从卡 5 和卡 4 分别取 10,136 B 与 21,504 B。两条流共用 NIC，约 20.74 μs 完成，保住第一步 64 token。四卡中，卡 2 补算仅用约 0.73 μs，但专家状态和上下文共用跨机端口，重入发生在故障后约 41.10 μs。保护所有层的健康步本身已增至 141.11 μs。同一物理时刻在各策略下可能遇到不同算子，故不能将工期差直接当作相同算子的加速比。

## 故障日历

先把故障日志中的物理根因映射到受影响的 rank、完整状态副本和最后可信的训练进度。例如，同一次掉卡、通信超时和作业重启只注入一次。设备仍在线但变慢、通信挂起和更新已污染，需要不同的计时起点。[十类故障与恢复选路](training-faults.md)

| 输入 | 单位与含义 |
|---|---|
| `horizon_s`、`trials`、`seed` | 观察墙钟窗口、重复次数、伪随机种子。停机期间继续计时和采样 |
| `faults.<名称>.scope` | `card`、`host`、`su` 按其物理成员影响副本。命名的网络或计算资源组用 `link`、`compute`，整作业用 `job`，这三者的目标编号为 0 |
| `rate_per_unit_hour` | 每个物理单元每小时的独立泊松根因事件率。分母含装机备卡。每个命名计算或链路资源组算一个单元。默认仅执行显式注入 |
| `trace` | 每行含 `at_s`、`fault` 和从零起的物理 `target`。可填该条日志对应的 `detect_s`、`repair_s` 覆盖类别默认值。显式事件与随机事件叠加；静默污染只用显式注入的首次错误时刻 |
| `detect_s`、`repair_s` | 从故障到检测、从检测到该根因物理维修完成的时间，均为秒。也可按故障类型填 `heartbeat` 计算检测延迟。单条日志的 `detect_s` 优先，包括 0 |
| `policy.control_plane` | 可选的告警队列、分层成员确认、进程分批启动与通信组重建。规模研究填 `policies.<名称>.control_plane`。详见[参数、算例和校准](control-plane.md) |
| `resources`、`bandwidth_fraction`、`capacity_fraction` | 原生 `link` 事件填带宽资源及剩余带宽比例；`compute` 事件填 FLOP/s 资源及剩余算力比例，如 `{scope: compute, resources: [npu0.compute], capacity_fraction: 0.5, repair_s: 60}`。故障期间继续推进，用同一张训练图计算各降速组合的步时。多个故障命中同一资源时取最低容量上限 |
| `checkpoint_interval_steps`、`checkpoint_write_s` | 按已提交优化步周期同步保存，写完才更新可用于恢复的 token 游标。省略间隔时仅有初始恢复点。与激活重计算各自配置 |
| `host_checkpoint` | 按每 rank 的权重分片、附加训练状态和两个方向的有效带宽计算同步保存与恢复时延。配置后省略固定的 `checkpoint_write_s` 和检查点加载 `restore_s` |

只有独立卡故障能够打断全作业时，健康状态的平均连续运行时间为 `1 / (在用卡数 × 单卡每小时率)` 小时。`stochastic_fault_rates` 给出这个基线。另按实际观测时间统计物理事件数和全停次数。多卡同时掉线以其共同根因注入一次，若将生产作业中断率用于拟合，需先按根因去重并核对在役卡时。

## 恢复策略与计时

| 策略 | 执行方式 |
|---|---|
| `global_restart` | 退回最近一次写完的检查点。待设备可用，重建通信组 `rebuild_s`、恢复训练状态 `restore_s`，再开始优化步 |
| `local_spare` | 同样回滚。在故障发生时预留同 SU 的健康备卡，检测后用 `swap_s` 切换。备卡不足或原卡修好更快时等待原卡。被换下的卡修好后可用于以后替换 |
| `replica_isolation` | 一般故障按 HSDP 状态域隔离。丢弃受中断的未提交步，由 `batch_policy` 决定后续哪些 DP 成员共同更新、每步提交多少 token。若全部完整状态副本都受损，回退为全局检查点恢复 |
| `tiered` | 在 `policy.actions`（规模研究用 `policies.<策略名>.actions`）为每个非降速根因指定一个动作。进程恢复期间保留健康进程，所有 rank 在一致的优化步边界恢复同步训练 |

原生训练按 `rank_order` 放置完整 PP 阶段，通过稠密及专家 FSDP 分片组归并共享状态的外层 DP 副本。一个物理 SU 可能横跨多个恢复单元。核对每个命中单元是否仍有完整的参数、优化器与数据状态。默认模式下，资源降速在原训练图与路由上重算代表步时，再折算步内进度。算子级模式按实际服务进度调度，配置 `reroute` 后可切换到备路。缩容对照用成员数和 batch 模型估计额外工作量；若新成员集合改变了拓扑或移除了慢卡，须对新布局单独校准步时。

### HSDP 域隔离与外层 DP 更新

设原来有 `D` 个等大、各自持有完整训练状态的域，现在有 `d` 个健康域。每域健康时执行 `m` 轮等大的 microbatch。每次 optimizer step 需要外层 DP 当前全体成员对同代梯度完成聚合。只有运行时能变更成员、修复通信域，并让故障域取得同代状态后重新加入，才可选择后两种策略。

| `mode: replica_isolation` 下的 `batch_policy` | 如何提交与计时 |
|---|---|
| `wait_for_all` | 原逻辑成员必须到齐。从中断到原成员恢复就绪，仿真暂停训练，再按原 batch 重跑。保留幸存状态。旧配置 `wait_for_full_batch: true` 沿用此语义。实机若能在同步前做部分计算，需另测暴露的等待。 |
| `fixed_reshuffle` | 缩为 `d` 个域，重新分派原来的 `D × m` 轮，提交原步的 token 数。填正整数 `microbatches_per_replica_step: m`，最忙域做 `ceil(D × m / d)` 轮。健康步的 `redistributable_step_fraction` 部分随额外轮数增长，另加每个降级步的暴露重分配开销 `reshuffle_overhead_s`。默认占比 1、额外开销 0，适合纯计算对照。 |
| `shrink`（默认） | 缩为 `d` 个域，各域仍做原工作量。等大域每步提交原 token 的 `d/D`，相同 token 目标可能需要更多次更新。默认代表步时沿用当前资源状态；实机若因通信组变化而改变步时，吞吐比应按 `(d/D) × 健康步时 / 降级步时` 复核。 |

**可复跑的对照。** 12 个 HSDP 域每域 8 轮，按每轮 1 秒、1 单位有效 token 的纯计算假设，健康时 8 秒提交 96 单位。1 域离线后，固定 batch 时 8 个域做 9 轮、3 个域做 8 轮，9 秒提交 96 单位，吞吐为健康值的 **88.9%**；缩小 batch 时 8 秒提交 88 单位，吞吐为 **91.7%**。原 DP 成员固定时离线期间提交数为零。算例把修复设为 288 秒以包含两种整数步长，三案重放同一物理事件。[三策略配置](../../../examples/training_reliability_hsdp_batch.yaml) · [分享对话中的推导](https://chatgpt.com/share/6b16a76b-69f4-83e8-bc95-9951b392cfd6)

按 `trials[].replica_step_profiles` 核对实际参训域数、最忙域轮数、提交数、执行秒数和最终保留的 token。域在步中修好时，当前步保持原分工，下一步才可重新入组。引擎核算工作量和游标；要求本步训练同一批样本时，部署还须迁移对应样本 ID、游标和随机数状态。每个域返回平均梯度时按实际参与损失的 token 数加权，尤其要计入 padding mask、packing 及多做的一轮。

### 按根因选择恢复动作

| 场景和动作 | 从故障到下一个优化步 |
|---|---|
| 可在线清除的瞬态故障，`step_retry` | 停止当前步，等待检测和故障清除，花 `rollback_s` 同步并回退。默认 `state_source: resident` 保留上一个完整步的权重、优化器和通信域，恢复相同数据游标后重新执行。若需从 Host 取回上一步权重，选 `state_source: host_memory` 和每步保存。保存中断时使用上一次完整写完的版本 |
| 故障进程重启，`process_restart` | 默认 `replacement: in_place` 等原设备可用。单卡单进程部署中，进程退出且设备健康可填 `scope: card`、`repair_s: 0`。用 `hot_replace` 可切到同 SU 的健康备卡，再花 `restart_s` 拉起进程，花 `rebuild_s` 重建通信组，然后从 Host 加载分片。只有受损进程重启。若幸存 rank 已越过检查点，所有 rank 需恢复到同一代权重 |
| 预启动热备，`process_restart` + `hot_standby` | 预留 `spares_per_su` 张卡，切换花 `swap_s`。热备进程已启动，可填 `standby_rebuild_s` 表示切换后剩余的组网时间。没有可用备卡或原地恢复更快时，执行原地启动和常规建链。被换下的卡在物理维修和预热完成后重新具备热备资格 |
| 作业级检修，`global_maintenance` | 所有 rank 停止。依次等待设备可用、执行 `maintenance_s` 停机检查、执行 `reschedule_s` 清理与重调度、执行 `restart_s` 全组启动预热、执行 `rebuild_s` 全量建链，再从 Host 读取完整检查点。预先安排的检修可在 `trace` 中注入一个 `scope: job`、`detect_s: 0` 的事件 |
| 已知首次污染时刻的 SDC，`trusted_rollback` | 对应故障设 `behavior: silent_corruption`。从注入到检测，训练和保存仍可进行，但新状态可能已污染。检出后隔离或修正根因、按需建链，全组读取污染前最后一代完整 Host 检查点。假定该代独立留存，轨迹给出的 `detect_s`、`repair_s` 要覆盖检测和处置成本。[可信回滚算例](../../../examples/training_reliability_sdc.yaml) |

硬故障从注入时刻停止该步。遇到重叠事件，物理检测和维修在墙钟上继续，分级策略按事件顺序串行变更通信成员和训练状态。Step 重试、进程和作业重启的 `phase_durations_s` 给出检测、控制等待、切换、回退、检修、重调度、进程启动、建链和 Host 加载各段；总和为该事件到计划就绪的时间。重跑使用当时资源状态下的步时，记在就绪后的训练执行中。SDC 可查 `trusted_checkpoint_step`、`quarantined_at_s`、`rollback_tokens` 以及窗口结束时待回滚的 `pending_rollback_tokens`。全停按墙钟区间并集计入 `global_stall_s`。

在随仓 SDC 算例中，第 2 步的检查点在 21 秒写完，24 秒首次污染。到 72 秒检出时，第 4、6 步已先后写完，两代都继承了污染。全组回到第 2 步，丢弃其后的 32 个已提交 token；78 秒恢复就绪，88 秒首次重新提交。48 秒检测窗口和 6 秒全停在账本中分别可查。[配置与假设](../../../examples/training_reliability_sdc.yaml)

### Host 内存检查点

每个 rank 的传输量 `S = weight_shard_bytes + other_state_shard_bytes`。权重按保存精度和实际分片填写，量化元数据计入分片。精确续训需要同一代的主权重、优化器状态、随机数和数据游标。随权重传输的附加状态填入 `other_state_shard_bytes`。示例每 rank 为 2 GB 权重加 6 GB 附加状态。初始代在计时开始前已就绪。

并行传输 `n` 个等大分片的时延为 `max(S / 单 rank 有效带宽, n × S / 共享有效带宽)`。保存用 `d2h_Bps`、`aggregate_d2h_Bps`，恢复用 `h2d_Bps`、`aggregate_h2d_Bps`，省略共享上限时按每 rank 并发带宽计算。使用跨主机内存副本时，有效带宽应覆盖网络、Host DRAM 和 PCIe/HCCS 路径上的瓶颈。报告的 `checkpoint_profile.snapshot_bytes` 为一代逻辑分片的字节数，做内存容量规划时另计写入中的新一代及镜像份数。训练等待整代写完，更新检查点与游标是原子操作。

`replica_isolation` 中，幸存域调整成员的控制开销填 `isolate_s`，故障域建链后从存活副本追赶的数据面耗时填 `restore_s`。两项可重叠。配置了 `host_checkpoint` 时，只有回退到全局检查点恢复才用上述 Host 加载公式替代 `restore_s`。[独立调整两面时延的算例](recovery-latency.md#跑一次成对实验)

正常的进程和作业重启假定至少有一套完整分片保存在故障域外或保持供电的 Host 内存。若全局断电会清空最后一套副本，在对应的 `job` 故障上设置 `destroys_host_checkpoint: true`。该试验记为 `unrecoverable`，可保留进度归零，物理故障日历继续到观测窗口结束。主机副本放置、同机缓存和跨机备份的具体实现可参照 Gemini 与 AITurbo。[Gemini，SOSP 2023](https://www.amazon.science/publications/gemini-fast-failure-recovery-in-distributed-training-with-in-memory-checkpoints) · [华为云 AITurbo](https://support.huaweicloud.com/usermanual-sfsturbo/sfsturbo_01_1001.html)

### 各阶段时延的公开依据

| 阶段 | 公开数据与示例取值 |
|---|---|
| 检测与 Step 回退 | ByteRobust 表 3 的巡检对 GPU 丢失为 10 s、NIC 崩溃为 30 s、OS 内核故障为 2 s。昇腾 MindCluster 描述了可修复 UCE 的进程内 Step 重试，其 3B 断点续训示例报告设备发现 <5 s、设备处理 <30 s。算例取瞬态检测 2 s、清除 4 s、回退控制 1 s 作为假设。重跑再使用场景步时。[ByteRobust 表 3](https://arxiv.org/html/2509.16293v1) · [MindCluster 恢复流程](https://www.hiascend.com/document/detail/zh/mindcluster/70rc1/clustersched/dlug/dl_resume_027.html) · [3B 测试口径](https://www.hiascend.com/document/detail/zh/mindcluster/70rc1/clustersched/dlug/dl_resume_104.html) |
| 进程启动、热切和建链 | TrainMover 图 15 的 GPT-5.12T MoE 消融中，全量和增量 CCL 分别约 51 s 和 7 s，冷启动基线 221 s 中预热约占 30%。示例借用 66 s 作新进程启动预热的估计，切换控制 2 s、原卡维修 600 s 单独设为假设。论文在 1,024 GPU 的整体停顿约 20 s，可作端到端对照。跨规模建链可另参考 Meta 定制 NCCL 在 16K 和 98K GPU 上的约 17 s 和 200 s，昇腾 HCCL 需要对应组网实测。[TrainMover §8.5](https://arxiv.org/html/2412.12636v3) · [FT-HSDP](https://arxiv.org/html/2602.00277v1) |
| 全局检修与重启 | 算例以 ByteRobust 表 6 中 InfiniBand 定向压力测试的 288 s 估算一次停机网络检查。TrainMover 表 1 的 8,192 GPU 作业平均停止清理 0.52 min、重调度 1.50 min、冷预热 1.80 min、NCCL 初始化 1.09 min。折算为 121.2 s 清理和调度、108 s 启动预热、65.4 s 建链。另有物理维修时，`repair_s` 只填检查以外的实际维修段。论文的远端检查点加载项由本场景的 Host 读回时间替换。[ByteRobust 表 6](https://arxiv.org/html/2509.16293v1) · [TrainMover 表 1](https://arxiv.org/html/2412.12636v3) |
| Host 保存与加载 | NVIDIA HGX 指南在单张 A100-SXM4-40GB 上用 32 MiB pinned buffer 测得 D2H 22,554.8 MB/s、H2D 22,865.7 MB/s。示例借用单卡值，并假设全局共享写带宽 65.536 TB/s、读带宽 32.768 TB/s。ByteRobust 表 8 报告 70B、2,048 卡的 Memory save 阻塞 1.84 s，异步优化后的阻塞为 0.04 s。异步阻塞与完整副本可读是两个测量终点。[HGX A100 带宽样例](https://docs.nvidia.com/datacenter/tesla/hgx-software-guide/index.html) · [ByteRobust §8.2.2](https://arxiv.org/html/2509.16293v1) |

随仓对照固定 8,192 个训练 rank、128 张备卡、20 s 步时以及同一条轨迹。下表四次恢复中控制面与数据面串行，状态就绪后还需 20 s 才能提交第一个优化步。这些数值来自组合参数的仿真。[配置及逐项来源](../../../examples/training_reliability_tiered.yaml)

| 注入与动作 | 控制面 | 数据面 | 到状态就绪 | 到首次成功提交 |
|---|---:|---:|---:|---:|
| 训练瞬态故障，Step 回退 | 7.00 s | 0 s | 7.00 s | 27.00 s |
| 同一掉卡事件，热替换 | 129.00 s | 0.35 s | 129.35 s | 149.35 s |
| 同一掉卡事件，预启动热备 | 19.00 s | 0.35 s | 19.35 s | 39.35 s |
| 全局计划检修，从 Host 读回 8,192 个分片 | 582.60 s | 2.00 s | 584.60 s | 604.60 s |

## 读取结果与校准

比较恢复方案时，以同模型、同满编规模、同 batch 和序列长度的健康吞吐 `Q0` 为基线。等效 TTR = 最终保留的有效 token / (`Q0` × 观察墙钟)；有效 MFU = 健康 MFU × 等效 TTR。分列健康期检查点或在线校验开销、全停秒数、降级运行秒数及吞吐、回滚的完整步与未完成步。若健康基线已含某项常态开销，就沿用该基线。相互独立的损失可折算为全停时间、降级期间相对健康吞吐的缺口、被丢弃进度的健康等效秒数；若已量到追回原进度，避免再叠加同一段重算。

`training_reliability.csv` 给出每种规模、策略、敏感性条件的汇总。`training_reliability.json` 保存每次试验、输入、首轮试验的全部事件记录和按故障类型汇总的恢复分位。相同装机拓扑、种子和故障率下，核对各策略的 `trace_sha256` 即可确认使用同一物理轨迹。降低单卡率时在基准轨迹中按概率保留事件，升高时叠加独立事件。其余根因和显式注入沿用原时刻与物理位置。半恢复时间场景缩放检测、物理维修、替换、隔离、重建和加载耗时，检查点写入时间单独控制。

- `wall_s_p50/p95` 按所有试验求最近秩分位。观察结束时尚未完工记为右删失，超出可观测范围的工期分位为 `null`。净吞吐与卡时按每次试验实际观察到的进度计算。
- `rollback_tokens` 是已提交后又被回滚的 token。故障时未完成的步以 `discarded_partial_token_equivalent` 记录。净吞吐的分子只计最终保留的有效 token。完工时刻取最后一次优化步提交，周期性保存只在后面还有训练工作时执行。
- `lost_card_hours` 等于总装机卡时减去产生已保留 token 所需的等效健康在用卡时，包含预留卡时与活跃卡损失。`effective_training_fraction` 按健康吞吐折算有效训练时间。最后一批超出预算的 token 不计收益。
- 按根因查看 `recovery_latency_by_fault` 的 P50/P95 和未观测数量。`interruption_stall_s` 是该事件的实际全停（SDC 从隔离起算），资源降速期间可继续训练时为零。`first_commit_at_s` 记录首次成功提交，`full_capacity_at_s` 记录受损资源与通信就绪，`full_throughput_at_s` 记录首个满编健康步开始。单次事件的 `*_due_s` 是计划时刻。多个事件若共享停顿，试验总量取 `global_stall_s`。
- 只看缺少副本期间的吞吐，用 `degraded_replica_net_tokens_per_execution_s`。它以这些步最终保留的 token 除以执行秒数，排除全停和保存；计算整场工期或有效 MFU 时使用包含这些时间的总墙钟。

规模示例以 100 亿有效 token 为目标，每组 32 条轨迹。在 102,400 卡、每 SU 1,024 卡的基准场景，全局重启、域内热备、按副本续训的 P50 工期依次为 17.94、11.48、9.96 小时。全局重启时，256 卡 SU 基准为 19.88 小时。只将大 SU 方案的各项恢复时长增加 20% 或 40%，对应 P50 为 19.59 或 21.42 小时。这两个样本点展示了恢复代价如何改变排序，实际选型应替换两种拓扑各自的步时和故障参数。[参数与随机种子](../../../examples/training_reliability_scaling.yaml)

**Atlas 950** 的保护参数面光模块故障可使链路带宽减半。随仓例只借用这项机制，四卡拓扑及时间参数为合成值。天翼云 9,216 卡报告可用来分别核对 910B2 的检测和恢复边界。950DT 的发生率需要本机型根因日志与在役卡时。[Atlas 950 故障快恢](https://support.huaweicloud.com/resmgmt-modelarts/resmgmt-a5_0007.html) · [天翼云测试](https://www.ctyun.cn/document/10541165/10724629)

**FT-HSDP** 算例复现论文 §6.1 的 18 分钟记账窗口。12 个完整副本各占 8,192 张 H100，全局策略停 600 秒，副本策略停 180 秒，再用 11 个副本工作 420 秒。用 `effective_training_fraction` 核对 `8/18` 和 `(8+7×11/12)/18`。此例的 token 单位归一化，目标设得大于窗口产出，检验的是窗口内的有效训练占比。[论文](https://arxiv.org/html/2602.00277) · [复现配置](../../../examples/training_reliability_ft_hsdp.yaml)

**生产校准**可参考 Aegis 的单卡统计与 Llama 3 的作业中断统计。AIReSim 提供了服务器、备机和维修队列的离散事件参考实现。[Aegis](https://www.usenix.org/system/files/nsdi25-dong.pdf) · [Llama 3 §3.3.4](https://arxiv.org/html/2407.21783v3#S3.SS3.SSS4) · [AIReSim](https://github.com/karthikp-ubc/airesim)

<!-- provenance: supernode-modeling/v1/722bee1df1295cc0b36fd2e277298dc4 -->
