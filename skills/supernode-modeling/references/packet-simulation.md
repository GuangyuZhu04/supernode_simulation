# 逐包逐跳通信仿真

本页描述原生事件图的完整分包。若需十万卡级推算、有限缓存、PFC/ECN 或 Flit/Credit，请使用 [`training-fidelity` 代表窗口](training-fidelity.md)，单独记录采样范围。两种入口的配置字段与计数范围不同。

适合分析短消息包头开销、尾包、突发汇聚、上下联速率不匹配和多跳流水。先核对[物理放置、集合通信算法与有向路径](topology.md)。消息来自真实执行图的传输事件，ring 多轮、all-to-all-v 非均匀矩阵和不同并行组会改变分包结果。仅有总线带宽和总字节时，先明确消息边界和路由假设。

## 配置与运行

将以下对象加入场景已有的 `hardware`。数值取自[双卡合成场景](../assets/packet-training.synthetic.yaml)，用于核算，不代表具体协议。省略整个对象沿用流体模型。

```yaml
hardware:
  packet_simulation:
    payload_bytes: 256
    header_bytes: 16
    max_packet_hops: 10000
    trace_limit: 1000
```

| 参数 | 解释 |
|---|---|
| `payload_bytes` | 必填正整数，每包最多承载的应用字节。按所选层次换算 MTU，记录已扣除的头部。 |
| `header_bytes` | 每包每跳固定额外字节，非负整数，默认 0。使用已扣协议损耗的 payload 带宽时，避免再收同样的包头开销。 |
| `max_packet_hops` | 单次图执行的逐跳传输次数上限，正整数，默认 200000。超限会在调度前报错。 |
| `trace_limit` | 按发送完成顺序保留的逐跳记录条数，非负整数，默认 1000。0 仅保留汇总。此上限独立于 `--full-detail`。 |

```powershell
$case = 'skills/supernode-modeling/assets/packet-training.synthetic.yaml'
python -m supernode_sim validate $case
python -m supernode_sim estimate $case -o outputs/packet-plan
python -m supernode_sim simulate $case -o outputs/packet-run
```

先看首份 `result.json` 的 `estimate.packet_plan`。逐消息计算 `ceil(payload / payload_bytes) × 跳数` 后求和。估算只给独占服务和依赖下界，未调度队列。若规模过大，优先用流体模型选代表性小场景，保留同一轮的竞争流、路由与到达依赖。缩短负载或增加预算时记录改变，勿为满足预算静默增大单包大小。

## 调度语义

1. 父事件通过依赖、槽位和内存准入后，先支付一次链路传播以外的额外启动延迟。所有源包在同一时刻可排队。零字节或空路径没有网络包。若原工作量是分数期望字节，尾包保留该期望值，真实报文研究应先提供整数消息。
2. 每条物理有向链路一个非抢占 FIFO。先到先服务，同时到达按包序号、事件 ID、跳序号确定顺序。每包只沿该消息已选路径转发，显式 ECMP 使用原有设备对哈希。链路忙到当前包发送完成，传播期间可发下一包。
3. 当前跳按 `payload + header` 消耗链路及其 `shared_group`。首跳和末跳分别计发送和接收侧的 payload 资源，如 HBM、注入、NIC、I/O 组。端点、共享链路组和计算在同一时钟上按现有归一化 max-min 规则分配速率。HBM 争用会延长正在发送的包。中间 CPU bridge 等额外工作按现有总量摊到包，未建模独立的桥接队列。
4. 存储转发要求整包收到才可进入下一跳。`delivery_s = end_s + 该跳 latency_s`，下一跳的 `arrival_s` 取此值。原传输事件持有通信缓冲和槽位，所有包送达后才释放并唤醒后继。父事件的 `startup_s` 仍列出原路径延迟预算，逐跳时间以包表为准，不能再加一次。

## 从结果定位瓶颈

- `simulation.packet_simulation` 给出已交付的 `packet_count`、已发送的 `packet_hops`、含包头的 `wire_bytes` 和逐跳排队总和 `queue_wait_s`。`links` 按物理资源汇总，`peak_backlog_packets` 包括正在发送的包。首跳排队还包含本消息自身的串行发送等待。判断跨流拥塞时，对比相同消息独占链路的结果。
- `packet_hops.csv` 与 `hops` 使用从 0 开始的 `packet_index`、`hop_index`，靠 `event_id` 关联父传输。按逻辑边 `link` 查看 `start_s - arrival_s` 排队、`end_s - start_s` 有效发送和 `delivery_s - end_s` 传播。`trace_truncated=true` 时明细为前缀，不能用它估计全样本分位数。
- 完整运行中，核对 `wire_bytes = Σ消息 (payload + 包数 × header_bytes) × 跳数`，等于 `estimate.communication.physical_bytes_by_domain` 各域之和。只加 `link:` 资源的工作量，排除共享组和端点。双卡算例每条消息走 4 跳，合计 `(13504 + 56 × 16) × 4 = 57600 B`，共 224 次发送。
- 关键路径按父传输的实际起止归入对应通信域，混合域归其他，包含流水填充、排队和争用。多个包可以同时等待，排队总和不能直接加进步时或 TTFT。[联合对照](tile-pipeline.md#双卡联合对照)中可查看开关对步时的影响。

## 验证和边界

先用独占单跳将短消息、整包和跨一个分包边界的发送时间对齐，再看多跳、双向并发及多发一收。等速独立 H 跳、N 个相同满包、端点无限快时，时间为 `Σ传播延迟 + (H + N − 1) × 每包线上字节 / 每跳有效带宽`。用单向有效速率，另留并发度、消息大小或 rank 放置作验证集。对比同边界的消息完成时延和每链路吞吐，区分仿真样本与线上 P99。

当前使用固定容量、无限 FIFO、固定路由，未模拟有限缓存回压、丢包重传、逐包喷洒、PFC/ECN 或拥塞控制器。使用普通 `simulate`，不与流式分块、`bandwidth_schedules`、训练加权 QoS 或 `operator_recovery` 组合。通信 profile 若命中，仍作为并行完成下界，核对 profile 覆盖和限制次数。保留 payload、包头和效率系数的来源。

<!-- provenance: supernode-modeling/v1/85f87c8b8a32546b9edd29a2981c3ecc -->
