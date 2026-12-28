# 故障恢复的控制面仿真

要解释恢复慢在哪一步，先区分检测、告警调度、等待前一次恢复、成员确认、设备等待、进程启动和通信组重建。对齐同一故障的事件时刻，再判断缩短哪个阶段能让数据恢复或首次提交提前。控制面与数据面的重叠及终点见[恢复时延口径](recovery-latency.md)。

## 两组可复跑的对照

```powershell
python -m supernode_sim validate examples/training_reliability_control.yaml
python -m supernode_sim simulate examples/training_reliability_control.yaml -o outputs/control-plane/native
python -m supernode_sim training-reliability examples/training_reliability_control_scaling.yaml -o outputs/control-plane/scaling
```

- [原生四卡](../../../examples/training_reliability_control.yaml)也可从 Web 选择“预训练故障 · 心跳检测、告警排队与通信组重建”。用 `report.md` 对照 `training_recovery_events.csv` 的加载起点。
- [大规模对照](../../../examples/training_reliability_control_scaling.yaml)用相同的单卡故障、分片大小和本地读带宽，只改变规模及控制策略。比较 `training_reliability.csv` 的控制面、数据面、全停和工期。两个例子均为合成参数。

原生配置放在 `workload.training.pretrain.reliability` 下。独立研究用 `policies.<策略名>` 代替 `policy`，另填 `clusters` 等[规模研究输入](training-reliability.md#运行入口)。以下为原生字段片段，时间均为秒，带宽为 B/s。

```yaml
faults:
  worker_exit:
    scope: card
    heartbeat: {interval_s: 2, missed: 3, timeout_s: 0.5}
    repair_s: 0
policy:
  mode: tiered
  actions:
    worker_exit: {kind: process_restart, restart_s: 1.5, rebuild_s: 0}
  control_plane:
    scheduler: {workers: 2, base_s: 0.2}
    membership: {fanout: 16, rounds: 2, latency_s: 0.0005, message_bytes: 256, bandwidth_Bps: 10000000, aggregate_Bps: 125000000}
    launch_parallelism: 8192
    communicator: {parallel_groups: 128, setup_s: 0.02, round_trip_s: 0.0005, metadata_bytes_per_rank: 1024, bandwidth_Bps: 80000000}
```

各部分可单独开启。保留原有固定检测、启动或建链参数时，省略对应模型。按步的 `process_restart` 还需 `host_checkpoint`，原生算子模式可用 `operator_recovery: {}` 从训练图取状态。单独的 `training-weak-study` 仍沿用其 MTTR 假设，需要比较这里的控制模型时，将候选步时和组规模带入 `training-reliability`。

## 阶段如何决定实际起止时刻

### 1. 心跳与告警排队

周期为 P，探测时刻为 `phase_s + kP`。从故障到下一次探测的等待为 W，恰在探测时发生故障时 W 为 0。连续丢失 M 次心跳后，检测用时为 `W + (M−1)P + timeout_s`。开启 `stagger` 时，按物理目标编号除以同类目标总数错开一个周期内的相位。轨迹和泊松事件都用同一规则。单条 `trace.detect_s` 优先，包括 0。故障类别的非零 `detect_s` 与心跳互斥，静默损坏仍用已知潜伏期。

调度器按告警到达时间先到先服务，同一时刻按物理轨迹顺序处理。每个告警占一个工作线程，耗时为 `base_s + per_target_s × 物理目标数`。主机、SU 和作业计实际覆盖的装机卡，链路改道计一个目标。调度器在派发后释放线程，纯降速无需派发。物理维修从检出开始，可与排队、派发和确认并行。独立研究的 `control_plane_factor` 缩放计算出的检测时长和控制服务用时，重新排队，保留物理维修时长。要研究真实心跳相位，直接改变周期并复跑。

### 2. 成员确认与等待

分级恢复和启用新模型的全局重启须等待前一次全局恢复屏障。局部链路切换在派发后花 `reroute.switch_s` 启用备路。梯度桶只确认当前桶的通信组。专家补算须等派发与必要的成员确认完成。HSDP 隔离时，幸存域调整成员可与故障域的维修、建链及追赶并行。

确认过程用管理网络上的分层收集与广播近似。令 n 为本层逻辑参与者数，f 为 `fanout`（每个小组含一名组长），下一层有 `g = ceil(n/f)` 名组长。令 m 为每条消息字节数。单向每层用时为

```text
latency_s + max((min(n, f) − 1) × m / bandwidth_Bps,
                (n − g) × m / aggregate_Bps)
```

省略 `aggregate_Bps` 时只取组长端带宽限制。递推到一名组长，累加后乘 `2 × rounds`。N 名参与者共传输 `2 × rounds × (N−1) × m` 字节。逻辑槽位可由管理代理代表，模型不要求掉线设备实际应答。全局恢复和首次隔离按全体在役槽确认，局部进程恢复按受损槽及其通信组直接同伴的并集确认。

### 3. 启动与建链

- 进程启动时间为 `ceil(实际需启动的 rank 数 / launch_parallelism) × restart_s`。省略并发数时按一批启动。启用分批启动后，整机热备选择会同时比较同 SU 健康备卡数量、维修、切换、剩余冷启动批次和建链时间。全部使用预启动进程时，可用 `standby_rebuild_s` 覆盖常规建链时间。
- 原生模式对训练图中有序 `communicator` 成员去重，保留物理 rank 布局。故障后备卡接管原有逻辑槽位。全局重建所有组，局部重建命中受影响槽位的组。未标明通信组的点对点传输不自动构成一组。
- 独立研究的 `clusters.<名称>.communication_group_sizes: [8, 1024, 8192]` 表示三套连续等分的组，每个大小都应整除扣除备卡后的在役卡数。重复大小表示独立的组族，省略时按一个全员组。单成员组无建链开销。此近似不反映任意交错的并行组。
- 启用 `communicator` 时将动作中的 `rebuild_s` 设为 0。[Ascend 950 模型](../../../docs/training/ascend950-hccl-recovery.md)指定 `kind: hccl_950`，按全局域、子域和实际邻接对分阶段估算，详见[配置示例](../../../examples/training_reliability_hccl950.yaml)。省略 `kind` 时使用下方通用模型。对 G 人组，用递归倍增的近似轮数和每名成员接收其余成员元数据的字节量估时。

```text
T组 = setup_s + ceil(log2(G)) × round_trip_s
      + (G−1) × metadata_bytes_per_rank / bandwidth_Bps
```

按组大小降序，每批至多 `parallel_groups` 个，批内取最大值，批间求和。这里的有效带宽按每个并发组的每个 rank 填写。成员协议的聚合带宽与建组并发约束各自作用于一次恢复。独立的局部恢复之间没有逐包争用模型，管理网络也不与训练流共享带宽。以上公式用于估计规模趋势，实际 HCCL/NCCL 初始化路径和缓存命中需用目标环境校准。

## 如何核对和校准

先读 `training_reliability.json` 的 `cases[].first_trial_incidents[].control_detail`。这里列计划服务时长、探测相位等待、调度排队、屏障等待、参与人数、通信组规模分布、消息字节与启动批次。对同一条记录再核对 `detected_at_s`、`dispatched_at_s`、`decision_started_at_s`、`membership_ready_at_s`、`process_ready_at_s`、`communication_ready_at_s`。未观测到的终点为 `null`。控制阶段的 `control_*_s_p50/p95` 按各自已完成的阶段统计，样本数和未观测数见 `recovery_latency_by_fault`。共享迁移会给每条根因保留自己的告警时延。

四卡示例中，故障发生在 25 和 28 μs，检测都在 40 μs。第二条告警等待调度线程 4 μs，在 48 μs 派发。它还要等第一条在 97.226 μs 读完状态，屏障等待约 49.226 μs。只增加调度线程可清除 4 μs 排队，无法提前解除这次屏障。

规模对照的控制面结果如下，数据面均为 0.4 秒。基线最多同时启动 8,192 个进程、建立 128 个组。两组增并发实验分别只改一项。局部重启依赖同代健康状态。

| 在役卡 | 全组重启 / s | 启动并发改为 32,768 / s | 建组并发改为 512 / s | 单进程重启 / s |
|---:|---:|---:|---:|---:|
| 16,384 | 10.070 | 8.570 | 9.811 | 8.158 |
| 98,304 | 27.471 | 13.971 | 25.916 | 8.158 |
| 196,608 | 48.387 | 21.387 | 45.240 | 8.158 |

生产校准优先用同一时钟上的探测日志、派发队列、成员表版本、每批进程就绪和各通信组建链结束时间。固定组人数改变并发，再固定并发改变组人数，分别拟合启动、建链固定开销和交换带宽。用未参与拟合的规模核对首次提交和满吞吐。[FT-HSDP §4–5](https://arxiv.org/html/2602.00277v1) 可校对成员确认边界，[TrainMover §8.5](https://arxiv.org/html/2412.12636v3) 可对照增量建链。跨平台时保留实测与假设的区分。

<!-- provenance: supernode-modeling/v1/75e5896ceb775d14ae68d04b8378bba4 -->
