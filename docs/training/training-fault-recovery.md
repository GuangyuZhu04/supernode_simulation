# 预训练故障与故障恢复使用指南

[文档目录](../README.md) · [训练仿真实验](training-experiments.md) · [项目首页](../../README.md)

先确定受影响的物理设备、通信组和状态副本，再根据仍然可用的进程、通信成员和可信检查点选择恢复方式。比较方案时，固定有效 token 预算，看工期、净吞吐、回滚和损失卡时。若观察时间固定，则比较窗口内最终保留的有效 token。

[选择入口](#选择入口) · [跑通示例](#跑通示例) · [对比恢复策略](#对比恢复策略) · [注入故障](#注入故障) · [选择恢复动作](#选择恢复动作) · [核对恢复时延与训练损失](#核对恢复时延与训练损失)

## 选择入口

完整的故障日历用于预训练。原生场景使用 `workload.training.kind: pretrain`，在 `workload.training.pretrain` 填 `dataset_tokens` 和 `reliability`，目标为 `dataset_tokens × epochs`。已有健康步时、只想比较大规模策略时，可以直接用独立研究清单。

| 能力 | 原生按步 `simulate` | 原生算子级 `simulate` | 独立研究 `training-reliability` |
|---|---|---|---|
| 时间依据 | 从训练图求代表步时 | 在故障附近展开算子、传输和资源争用 | 各集群分别提供 `step_time_s`，共用顶层 `target_tokens` |
| 配置入口 | `reliability` 下省略 `operator_recovery` | 加 `operator_recovery: {}` | 清单顶层填写 `clusters`、`policies`、`faults` 等 |
| 掉卡、主机、整 SU、作业故障 | 支持 | 支持 | 支持 |
| 慢卡和慢链路 | 按受损资源组合重算步时 | 按受影响事件的实际进度计时 | 无训练图，不接受 `compute` 或 `link` |
| 同 SU 换备、HSDP 域隔离、静默损坏、最后一份 Host 快照丢失 | 支持 | 不支持 | 支持 |
| 链路分块续传、梯度桶重试、同代副本迁移、专家补算 | 不支持 | 支持，见下方前提 | 不支持 |
| 心跳检测、告警排队、成员确认和建组 | 支持，通信组来自训练图 | 支持，局部恢复按命中的通信组 | 支持，可指定通信组规模，默认全员组 |
| [Ascend 950 通信域重建](ascend950-hccl-recovery.md) | 支持冷建、快照及换备回退 | 按训练图统计邻接对，命中在途桶时可复用全局域 | 按连续分组的环估算邻接对 |

[网页“离散事件仿真”](../guides/web-interface.md#预训练故障与故障恢复)支持两种原生模式。`estimate` 只做估算。单独的 [`training-weak-study`](../../skills/supernode-modeling/references/training-weak-study.md) 用自身的 MTTR 和降级步时假设比较有效 MFU。推理或请求服务可用[硬件带宽时间表](../guides/modeling.md#按仿真时间调整带宽)模拟带宽变化，不执行这里的训练回滚。

## 跑通示例

按[使用方法](../../README.md#使用方法)准备环境后，从仓库根目录执行。先校验并运行两张卡先后掉线的原生场景，再比较全组重启和副本隔离。独立清单由对应子命令直接校验。[所有示例的运行命令](../../skills/supernode-modeling/references/training-reliability.md#运行入口)

```powershell
python -m supernode_sim validate examples/training_reliability_control.yaml
python -m supernode_sim simulate examples/training_reliability_control.yaml -o outputs/control-plane/native
python -m supernode_sim training-reliability examples/training_reliability_planes.yaml -o outputs/recovery-planes/paired
```

- 打开第一组的 `report.md`。在[四卡算例](../../examples/training_reliability_control.yaml)中，两次故障在 25 和 28 μs 发生，都在 40 μs 检出。第二条告警等调度线程 4 μs，又等第一次恢复完成约 49.23 μs。可用 `training_recovery_events.csv` 的 `restore` 行核对两次加载的起止时间。
- 打开第二组的 `training_reliability.csv`，筛选 `variant=baseline`。在[两域算例](../../examples/training_reliability_planes.yaml)中，全组重启和域隔离的恢复总时延均为 14 秒，作业分别全停 14 秒和 12 秒。隔离方案中，幸存域能在故障域追赶完成前继续训练。

这些数值来自合成配置，用于核对时序。评估实际集群时应替换故障率、控制参数、状态量和有效带宽，记录测量来源。

## 对比恢复策略

**已有健康步时，比较训练工期。** 第一条命令比较万卡和十万卡集群的全组重启、同超节点换备与副本隔离。第二条比较进程启动、通信建组的并发度与局部重启。第三条按故障类型选择重跑训练步、热替换进程或全局检修。各目录的 `training_reliability.csv` 汇总工期、净吞吐和损失卡时。

```powershell
python -m supernode_sim training-reliability examples/training_reliability_scaling.yaml -o outputs/reliability/scaling
python -m supernode_sim training-reliability examples/training_reliability_control_scaling.yaml -o outputs/control-plane/scaling
python -m supernode_sim training-reliability examples/training_reliability_tiered.yaml -o outputs/reliability/tiered
```

**已有训练图，定位一次中断。** 运行[算子级掉卡示例](../../skills/supernode-modeling/references/training-reliability.md#算子级故障恢复)，在 `report.md` 看首次有效提交时间，再查 `training_recovery_events.csv` 中的在途传输、读回分片和重放算子。

```powershell
python -m supernode_sim simulate examples/training_reliability_operators.yaml -o outputs/operator-recovery
```

如果需要在同一条故障轨迹上比较多种处理方式，可以直接运行下列脚本。每个输出目录都含 `comparison.csv`，梯度桶和副本实验另有 `comparison.svg`。相关研究与原型见[训练恢复调研](training-recovery-survey.md)。

| 要比较的恢复方式 | 在仓库根目录运行 | 输出目录 |
|---|---|---|
| [通用建组、Rank Table 冷建与快照恢复](ascend950-hccl-recovery.md) | `python -m docs.examples.compare_hccl_recovery` | `outputs/hccl950/` |
| [集合通信分块重传与改道](../../skills/supernode-modeling/references/training-reliability.md#集合通信分块重传与改道) | `python -m docs.examples.compare_link_recovery` | `outputs/reroute/` |
| [DP 梯度桶局部重试](../../skills/supernode-modeling/references/training-reliability.md#dp-梯度桶局部重试) | `python -m docs.examples.compare_bucket_recovery` | `outputs/buckets/` |
| [HSDP 副本迁移与 MoE 专家补算](../../skills/supernode-modeling/references/training-reliability.md#hsdp-副本迁移与-moe-专家分区补算) | `python -m docs.examples.compare_replica_recovery` | `outputs/replica-study/` |

## 注入故障

在 `faults` 定义根因，用 `scope` 说明物理影响范围。把同一次掉卡引发的通信超时和作业中止关联到同一根因，避免重复注入。物理编号从 0 开始，时间用秒，带宽用 B/s。

| 要模拟的现象 | 输入与边界 |
|---|---|
| 单卡不可用、单卡单进程退出 | `scope: card`，`target` 为物理卡号。只有进程退出且设备可用时可填 `repair_s: 0` |
| 主机复位、整个超节点失联、全作业检修 | 分别用 `host`、`su`、`job`。目标为主机号、SU 号或作业 0。主机和 SU 会连同范围内的备卡一起受损 |
| 算力下降 | `compute` 指定 FLOP/s 资源和剩余比例 `0 < capacity_fraction < 1`。例如 `resources: [npu0.compute]`。训练可继续推进 |
| 端口或链路降速 | `link` 指定带宽资源和剩余比例 `0 < bandwidth_fraction < 1`。同一资源上重叠的降速取最低上限。两种资源组的 `target` 均为 0 |
| 物理断链 | `bandwidth_fraction: 0` 需要算子级、显式拓扑和覆盖受影响端点对的 `reroute.routes`。备路须留在原 SU 或 SO 网络，避开改道故障边 |
| 静默数据损坏（SDC） | `behavior: silent_corruption`，显式注入**首次污染**时刻，`detect_s` 为潜伏时间。检测前可能继续提交并写入受污染的检查点 |
| 作业事故同时清空全部 Host 快照 | 在 `job` 故障上设置 `destroys_host_checkpoint: true`，需配置 `host_checkpoint`。该试验记为 `unrecoverable`，可保留进度归零 |

通信挂起、软件异常、机柜供电故障等按实际失联范围和可用状态映射到上述输入。模型不自动诊断根因，也不自动推断任意故障的级联范围。[物理故障、通信与状态、可信进度的映射](../../skills/supernode-modeling/references/training-faults.md)

**两种注入方式可以叠加。** 用 `trace` 重放日志，单条记录可覆盖从故障到检测的 `detect_s` 和从检测到修复的 `repair_s`。用 `rate_per_unit_hour` 按物理单元独立采样泊松事件，装机卡数包含备卡。设置随机种子 `seed`、试验次数 `trials` 和观察窗口 `horizon_s`。全停期间故障与维修仍继续。SDC 只接受显式轨迹。

例如，保留[四卡按步场景](../../examples/training_reliability_atlas950.yaml)的其余设置，把 `reliability` 下的 `faults` 和 `trace` 替换为以下两项，即可观察慢卡后又掉卡的情况。

```yaml
faults:
  slow: {scope: compute, resources: [npu0.compute], capacity_fraction: 0.5, repair_s: 0.1}
  loss: {scope: card, detect_s: 0.1, repair_s: 0.4}
trace:
  - {at_s: 0.01, fault: slow}
  - {at_s: 0.18, fault: loss, target: 2}
```

## 选择恢复动作

先选 `policy.mode`。在独立研究中，每个 `policies.<方案名>` 对应一套策略。**换卡、恢复训练状态、保留已提交进度是三个独立判断。**

| 策略 | 恢复范围与回退条件 | 随仓示例 |
|---|---|---|
| `global_restart` | 等设备可用，全组回到最近写完的检查点，建链、读回并重跑 | [降速与掉卡](../../examples/training_reliability_atlas950.yaml) |
| `local_spare` | 在同 SU 选择健康备卡，缺少备卡或修好原卡更快时原地等待。换卡后仍全组回滚 | [多规模策略与故障率对照](../../examples/training_reliability_scaling.yaml) |
| `replica_isolation` | 保留健康 HSDP 状态域。可等待全员 `wait_for_all`、重分微批保持 batch `fixed_reshuffle`、缩小 batch `shrink`。全部状态域受损时全局回退 | [三种 batch 策略](../../examples/training_reliability_hsdp_batch.yaml) · [FT-HSDP 窗口](../../examples/training_reliability_ft_hsdp.yaml) |
| `tiered` | 为每个非降速根因配置一个 `actions.<故障名>`。按下表选择动作，`link` 与 `compute` 不填动作 | [分级恢复](../../examples/training_reliability_tiered.yaml) |

| 根因和可用状态 | 选择与实际执行方式 |
|---|---|
| 瞬态故障，步起点仍可信 | `step_retry` 保留驻留状态并重跑未提交步。选 `state_source: host_memory` 时需每步保存 |
| 进程退出，有同代检查点 | `process_restart` 原地重启。按步模式还可选 `hot_replace` 或预启动的 `hot_standby`。只重启受损进程，幸存者领先于检查点时全组读回同一代 |
| 全局检修或静默污染 | 常规 `job` 在分级策略下用 `global_maintenance`。SDC 用 `trusted_rollback`，从污染前最后可信快照恢复。[跨两次保存的 SDC 算例](../../examples/training_reliability_sdc.yaml) |
| 梯度归约瞬态失败，成员和 HBM 快照仍存活 | 算子级 [`gradient_bucket_retry`](../../examples/training_reliability_buckets.yaml) 只恢复并重新归约受损的扁平 DP 环形 AllReduce 梯度桶。无法唯一定位在途桶时退到整步重试 |
| 掉卡，但同代、同分片的健康副本可用 | 算子级 [`replica_restart`](../../examples/training_reliability_hsdp_peer.yaml) 分别选择稠密和专家状态来源，迁回原槽位。找不到完整来源或版本不安全时回退 Host |
| 被保护的 MoE 专家前向计算中断 | 在 `replica_restart` 下加 [`expert_replay: true`](../../examples/training_reliability_experts.yaml)，用镜像输入补算并回传上下文。未命中受保护的计算时，优先迁移状态后重跑整步 |

**链路改道**直接配在 [`faults.<故障名>.reroute`](../../examples/training_reliability_reroute.yaml)。按最后确认的完整分块续传，区分重复发送和后续直接走备路的新流。对比结果要看实际 `effect` 和 `fallback_reason`，不能只看请求的策略名。

**搭配限制。** 原生算子级只接受无备卡的 `global_restart` 和 `tiered`。它沿拓扑计算保存和读回，不能再叠加非零固定写入或加载时长，也不能与 `hardware.bandwidth_schedules` 混用。`replica_restart` 要求优化器状态常驻卡上，不能同时开 `reroute`。专家补算限受保护的前向分区，暂不支持任意流水线微批迁移。[算子与布局限制](../../skills/supernode-modeling/references/training-reliability.md#仅补算受损专家分区)

**检查点。** 用 `checkpoint_interval_steps` 指定每隔多少个已提交步保存一次，省略时仅有初始恢复点。只有完整写完的一代可用。按步模式可以用固定写入和加载时间，或由 `host_checkpoint` 的分片字节及并发带宽计算。按步分级策略中，需读回的动作必须有 Host 快照。算子级可从常驻状态推导分片，优化器卸载时需显式指定。这里保存的是可续训状态，和激活重计算、仿真器自身的断点续跑分别配置。

## 核对恢复时延与训练损失

**恢复总时延 = 控制面 + 数据面 − 两面重叠。** 控制面计入检测、调度、等待设备可用和必要建链，数据面计入状态加载、续传、重归约或局部补算。两者都完成时，受影响的操作恢复就绪。健康副本可能更早提交，整步重放和追回进度另计。

| 需要回答的问题 | 从哪里读数 |
|---|---|
| 检测、调度还是通信组重建慢？ | `training_reliability.json` → `cases[].first_trial_incidents[].control_detail` 是计划分项。可启用 `faults.<名称>.heartbeat` 及 `policy.control_plane`，分别观察排队、屏障等待、成员确认、启动批数和建链。[多规模控制面对照](../../examples/training_reliability_control_scaling.yaml) · [公式与校准](../../skills/supernode-modeling/references/control-plane.md) |
| 950 的通信域在哪一阶段就绪？ | [四卡示例](../../examples/training_reliability_hccl950.yaml)使用 `policy.control_plane.communicator.kind: hccl_950`。在 `control_detail.hccl.stages` 核对计划时长与各阶段实际观测到的完成时刻，再查 Host 状态读回或同代副本迁移的起点。 |
| 从故障到恢复、首次提交、满吞吐分别要多久？ | 逐故障看 `control_plane_s`、`data_plane_s`、`recovery_overlap_s`、`recovery_total_s`。可运行、首次提交和首个满编健康步开始分别看 `training_runnable_at_s`、`first_commit_at_s`、`full_throughput_at_s`，减 `at_s` 得故障后经过时间。[各动作的完成条件](../../skills/supernode-modeling/references/recovery-latency.md) |
| 作业真正停了多久，损失多少工作？ | `cases[].trials[]` 的 `global_stall_s` 按停顿区间并集计算。另看 `degraded_window_s`、已提交后回退的 `rollback_tokens`、未完成步的 `discarded_partial_token_equivalent`。重叠故障的停顿不可直接相加 |
| 重传、迁移和重算了多少？ | 原生算子级用 [掉卡与重放算例](../../examples/training_reliability_operators.yaml)核对 `training_recovery_events.csv`。首条试验的明细受 `max_trace_events` 限制，完整统计看每次试验的 `operator_recovery`。常规 `events.csv` 只对应基准训练图 |
| 哪种方案更适合固定训练目标？ | `training_reliability.csv` 比较工期分位、净有效 tokens/s、有效训练占比和损失卡时。固定布局与故障率时先核对各试验 `trace_sha256`。原生模式的备卡在参训卡外另加，独立研究从装机预算内预留 |

**读数边界。** `*_due_s` 是计划时刻，`*_at_s` 是已观测时刻。值为 `null` 表示尚未观测到完成，纯降速等无对应恢复动作的事件省略两面时延。工期分位保留未完成试验的排序位置。恢复分位只统计对应的已观测样本，按根因检查 `recovery_latency_by_fault` 中的 `observed`、`pending_at_end`，不要把各阶段 P95 相加。比较策略时也应计入健康步的保存、梯度快照和专家镜像成本。

**未完工与不可恢复如何区分？** [FT-HSDP 算例](../../examples/training_reliability_ft_hsdp.yaml)故意把目标设得高于 18 分钟窗口的产出。全组重启和副本隔离都已恢复训练，两组均为 `completed=false`、`unrecoverable=false`。此时看 `effective_training_fraction`，两组分别为 44.4% 和 80.1%。若最后一份 Host 检查点被销毁，试验才会标记为 `unrecoverable=true`。
