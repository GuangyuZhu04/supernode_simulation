# L0–L4 特性对照与联合配置

[五级总览](README.md) · [L0 资源下界](l0.md) · [L1 调度](l1.md) · [L2 分块与分包](l2.md) · [L3 缓存与拥塞](l3.md) · [L4 微操作与信用流控](l4.md)

**只运行 L4 就能同时使用 L2 的分块流水和分包、L3 的缓存与 Bank 冲突、L4 的微操作和 HBM 行访问。** 网络流控按域选择。要让超节点内走 Flit/Credit、跨超节点走 PFC/ECN，可沿用[示例清单](../../examples/training_fidelity.yaml)中 `network` 下的 `l4_credit_domains: [SU]`。

在仓库根目录按目的选择一条命令。第一条只生成 L4 结果，第二条在同一清单下分别运行五级，便于比较资源下界和各级步时。

```powershell
python -m supernode_sim training-fidelity examples/training_fidelity.yaml --levels L4 -o outputs/levels/L4
python -m supernode_sim training-fidelity examples/training_fidelity.yaml --levels L0 L1 L2 L3 L4 -o outputs/levels/all
```

[`run_training_fidelity()`](../../supernode_sim/training_fidelity.py) 为每个“模型 × 卡数 × 级别”组合独立调用 `run_case()`。省略 `--levels` 也会运行全部五级。指定多级只增加对照场景，同一配置下的 L4 结果保持一致。各级耗时不能相加。

## 五级特性对照

“有”表示该级包含对应模型，具体开销取决于输入。“可选”表示可以通过配置开关或提供参数启用。“—”表示该级未模拟该项。表中“L2 缓存”指芯片的二级缓存，它的命中和淘汰从 **L3 仿真**开始建模。

| 机制 | L0 | L1 | L2 | L3 | L4 |
|---|---|---|---|---|---|
| 模型参数、有效 FLOPs、每卡 HBM 容量准入 | 有 | 有 | 有 | 有 | 有 |
| CP、EP、FSDP、DP 的 SU/SO 发送载荷 | 有 | 有 | 有 | 有 | 有 |
| 单步计时 | 资源下界 | 阶段调度 | 阶段调度 | 阶段调度 | 阶段调度 |
| 三类 FP8 算子组的服务时间 | 分资源统计 | Roofline | 分块流水 | 流水与缓存 | 流水、缓存与微操作 |
| 集合通信启动、计算通信重叠与 FSDP 预取调度 | — | 有 | 有 | 有 | 有 |
| GEMM Tile 补齐、单双缓冲 | — | — | 有 | 有 | 有 |
| MTE2、MTE1、Cube、FixPipe 流水 | — | — | 有 | 有 | 有 |
| 网络分包、包头、尾包与多跳传输 | — | — | 有 | 有 | 有 |
| L2 缓存命中与 LRU 淘汰 | — | — | — | 有 | 有 |
| UB Bank 冲突与向量尾处理依赖 | — | — | — | 有 | 有 |
| 多跳交换机缓存约束 | — | — | — | 有限队列 | 有限队列或信用池 |
| PFC 暂停与 ECN 调速 | — | — | — | 可选 | 未选信用的域可选 |
| 微操作发射间隔、寄存器容量与在途上限 | — | — | — | — | 有 |
| HBM 通道、Bank、行命中与开行 | — | — | — | — | 有 |
| NoC 带宽与跨 Die 读取 | — | — | — | — | 有，跨 Die 需多 Die |
| Flit 补齐与 Credit 流控 | — | — | — | — | 按域选择 |
| 板卡与互联能耗、温度 | — | — | — | — | 可选 |

**从低级切到高级时有三处容易误读。**

- **L0 到 L1**。两级共用工作量和容量公式。L0 允许资源完全重叠，预取层数仍影响容量。L1–L4 计算阶段依赖和暴露通信。若要查看 L0 的独立资源下界，需在 `--levels` 中包含 L0。
- **L1 到 L2**。L2–L4 用三个代表矩阵和分域消息的服务时间替换 L1 对应的估计，再按原有调度重新计算重叠。Adam 仍使用独立的 FP32 模型。不能把 L1 的服务时间再加到新结果上。
- **L2 到 L4**。L3 和 L4 保留分块、分包，进一步处理缓存复用和争用。L4 只有选中信用流控的域会替换 L3 的网络反馈机制。各级均使用均衡代表卡，L2–L4 只在有限窗口内展开局部事件，无法还原全系统逐卡、逐指令、逐 Flit 的完整周期轨迹。

## 一份清单如何配置五级

可直接用上面的示例运行。要手动调参，在清单副本中保留 `models`、`cards`、并行布局、`hardware`、`assumptions`、`source` 和可选的 `energy`。用下面的片段**替换**已有的 `schedule`、`compute`、`network` 三个顶层字段，避免重复定义。片段展开了示例使用的部分默认值。

```yaml
schedule:
  # L0–L4 的容量预留，L1–L4 的重叠调度
  prefetch_layers: 1
  attention_tiles: 4
  moe_chunks: 4
  overlap_efficiency: 0.75

compute:
  # L2–L4 分块流水
  tile_m: 128
  tile_n: 128
  tile_k: 64
  input_buffers: 2
  active_cores: 32

  # L3–L4 缓存采样与 UB Bank
  sample_k_slices: 16
  l2_sets: 16384
  l2_ways: 8
  line_bytes: 128
  ub_banks: 16
  ub_stride_bytes: 32

  # L4 发射、寄存器、跨 Die 与 HBM
  max_outstanding: 16
  register_bytes: 4096
  dies: 2
  inter_die_Bps: 4.0e+12
  hbm_channels: 16
  banks_per_channel: 16

network:
  # L2–L4 分包与多跳
  payload_bytes: 4096
  header_bytes: 64
  su_hops: 2
  so_hops: 4
  sample_packets: 128

  # L3–L4 多跳缓存，反馈开关只作用于采用有限队列的路径
  buffer_bytes: 131072
  pfc_enabled: true
  ecn_enabled: true

  # L4 在 SU 启用信用流控，SO 沿用有限队列与反馈
  l4_credit_domains: [SU]
  flit_bytes: 256
  credit_flits: 512
```

清单由 [`FidelityStudy`](../../supernode_sim/training_fidelity.py) 统一校验。字段出现在 `result.json` 的 `config` 中，只说明它已被解析。例如，L0 不使用 `overlap_efficiency` 计算步时，L2 不使用 `l2_ways` 计算命中率。应通过各场景的结果字段确认哪些机制实际参与了计算。

## L4 如何同时使用两种流控

**两种流控可以分别用于 SU 和 SO。同一条多跳路径只能选一种。** 下表假定 SU、SO 均为多跳且 `pfc_enabled`、`ecn_enabled` 均为 `true`。SU 指超节点内通信，SO 指跨超节点通信。

| `network.l4_credit_domains` | SU | SO | 适合的对照 |
|---|---|---|---|
| `[SU]` | Flit/Credit | PFC/ECN | 复现随仓示例的域内信用与跨域反馈组合 |
| `[SO]` | PFC/ECN | Flit/Credit | 只在跨域链路引入信用流控 |
| `[SU, SO]` 或省略该字段 | Flit/Credit | Flit/Credit | 在两个域都启用信用流控 |
| `[]` | PFC/ECN | PFC/ECN | 固定 L3 网络机制，单独比较 L4 计算侧变化 |

[`network_probe()`](../../supernode_sim/fidelity_network.py) 对选中域按包补齐到整 Flit，多跳路径使用信用池，PFC 和 ECN 开关在这些路径上不参与调速。未选中域继续使用有限队列，PFC 和 ECN 可以分别关闭。单跳路径的 `control` 为 `direct`，选中域仍执行 Flit 补齐，跳过交换机排队与信用等待。

下面是合成 10T、100,000 卡场景的复算值。只改动 `l4_credit_domains`，其他字段沿用上面的配置。三类计数均来自局部采样窗口，步时为外推结果。实机建模时应按目标互联协议选域。

| 信用域 | 信用返回次数 | PFC 暂停次数 | ECN 标记次数 | 步时（秒） |
|---|---:|---:|---:|---:|
| `[SU]` | 13,002 | 11 | 383 | 21.120125 |
| `[SO]` | 12,290 | 6 | 576 | 18.638834 |
| `[SU, SO]` | 25,292 | 0 | 0 | 18.430929 |
| `[]` | 0 | 17 | 959 | 21.328030 |

## 从结果确认特性生效

打开输出目录的 `result.json`，按 `model`、`cards`、`level` 选择 `status=feasible` 的 `cases[]`。下表的路径从该场景起算。

| 级别 | 检查方法 |
|---|---|
| L0 | 查看 `resource_bounds_s` 和 `operator_trace.limiting_resource`。步时为最大资源时间，`expansion.phase_nodes` 为 0。 |
| L1–L4 | 查看 `phase_graph.adam.end_s` 是否等于步时。用 `overlap_s` 检查 CP、EP 和 FSDP 的重叠分项。 |
| L2–L4 | 查看 `compute_probes.routed_experts.wave_cycles` 和 `network_probes["cp_kv_and_dkv.SU"].packet_count`，核对分块周期和每轮包数。 |
| L3–L4 | 查看 `sample_metrics` 下的 `l2_hit_fraction`、`bank_conflict_cycles`、`pfc_pauses` 和 `ecn_marks`。零次冲突或暂停也可能是当前输入没有触发该事件。 |
| L4 | 在 `compute_probes.dense_and_shared` 下查看 `controller` 和 `vector.outstanding_wait_cycles`。再检查各网络路径的 `control`。能耗和温度分别需要 `energy` 和 `energy.thermal`。 |

例如，示例中 `network_probes["fsdp_ag_dense.SU"].control` 应为 `flit_credit`，`network_probes["fsdp_ag_dense.SO"].control` 应为 `finite_fifo_delayed_feedback`。只为存在非零载荷的域生成路径。若某条路径缺失，先检查 `comm_by_collective` 中对应集合通信的 `su_bytes` 和 `so_bytes`。
