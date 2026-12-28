# 控制面与数据面恢复时延

先确定用户关心的终点。**恢复对象就绪**看 `recovery_total_s`，**训练停了多久**看 `global_stall_s`，**何时又有有效更新**看 `first_commit_at_s − at_s`。例如链路备路已经就绪时，在途流可能仍要续传。健康副本也可能已经提交了更新，而故障域仍在追赶。

需要解释检测周期、并发告警、成员变更或 HCCL 建组开销时，用[控制面分阶段模型](control-plane.md)。分项在训练日历推进前生效，直接影响状态搬运、续传或局部补算的开始时间。已有实测时可按阶段保留固定耗时。

## 一次故障怎样计时

原生 `simulate` 及独立 `training-reliability` 自动输出分项。独立研究导出 JSON 和 CSV，原生报告及 Web 另列首条试验前 10 次故障。打开 `training_reliability.json` 查看两个层次的记录。

- `cases[].first_trial_incidents[]` 按实际动作 `effect` 选择终点，回退原因看 `fallback_reason`，单次故障对应的全停看 `interruption_stall_s`。
- `cases[].trials[]` 的 `global_stall_s` 是整次试验全停区间的并集，`trace_sha256` 用于核对故障轨迹。多次告警可能共享一次停顿。

时间均为秒，`*_at_s` 是观测到的绝对时刻，`*_due_s` 是计划时刻，以下时长字段可直接使用。

| 时长 | 计量范围 |
|---|---|
| 控制面 `control_plane_s` | 从根因发生 `at_s` 到 `control_ready_at_s`。含检测、等待可用设备或换备、控制排队、回退、调度、启动与必要建链。等待维修只计这条路径实际等待的部分。用 `phase_durations_s` 和设备、进程里程碑进一步区分等待与控制软件开销 |
| 数据面 `data_plane_s` | 状态加载、续传、快照恢复与重归约、专家补算及回传耗时。并发流按完成时间计一次，包含共享带宽引起的等待。正常快照写入、故障前作废的工作和就绪后整步重放另计 |
| 两面重叠 `recovery_overlap_s` | 同一故障中，数据恢复与控制流程同时进行的墙钟时间。健康算子与恢复的并行另看梯度桶的 `overlap_compute_s` 等记录 |
| 数据面暴露时延 `data_plane_exposed_s` | 数据面减去两面重叠，即控制就绪后还要等多久。局部恢复时，其他训练工作仍可推进 |
| 恢复总时延 `recovery_total_s` | `recovery_ready_at_s − at_s = 控制面 + 数据面 − 两面重叠 = 控制面 + 数据面暴露时延` |

| 恢复对象 | 控制就绪 | 数据恢复完成 |
|---|---|---|
| 全局重启、进程换备、检修、Step 重试、可信回滚 | `communication_ready_at_s`，含必要的控制等待与回退 | `state_loaded_at_s`。驻留重试无需读回时，数据面为 0。静默损坏从首次污染开始计时，作业停顿从隔离开始 |
| HSDP 域隔离 | 同时需要的幸存域隔离 `isolation_ready_at_s` 与故障域建链取较晚者 | 故障域建链后开始追赶，至 `state_loaded_at_s`。两面均完成才算恢复就绪。幸存域可提前继续，满编训练还要等步边界 |
| 链路改道 | `route_ready_at_s`，按合并告警后的实际备路就绪时间计算 | `retry_complete_at_s`，取切路时在途流中最后一条续传完成的时刻。排除切路后新发的流。无在途流时数据面为 0，主路提前修好也不会让已切换的流提前完成 |
| DP 梯度桶 | 通信组就绪 `communication_ready_at_s` | HBM 快照恢复后重做归约，至 `bucket_commit_at_s`。此时其他桶可能尚未完成 |
| 同代副本迁移、专家补算 | `communication_ready_at_s` | `rejoined_at_s`，等待必要的状态和上下文全部到达。建链前已执行的补算按 `expert_started_at_s` 至 `expert_done_at_s` 与控制窗口的交集，同时计入数据面及重叠 |

纯降速、只命中备卡、已失去最后可信副本等没有对应恢复动作时，不提供分面字段。执行了恢复但某阶段未完成时，对应值为 `null`，检查观察窗口和后续故障。按步估时省略了实际存在的加载或其他开销时，模型中的 0 仅表示未单独计费。只有端到端实测时，先保留总量并标记拆分假设，避免从同一个总量重复收取加载或建链时间。

## 跑一次成对实验

```powershell
python -m supernode_sim training-reliability examples/training_reliability_planes.yaml -o outputs/recovery-planes/paired
python -m supernode_sim simulate examples/training_reliability_reroute.yaml -o outputs/recovery-planes/reroute
python -m supernode_sim simulate examples/training_reliability_experts.yaml -o outputs/recovery-planes/experts
```

[按步示例](../../../examples/training_reliability_planes.yaml)固定同一条掉卡轨迹。全组重启基线的检测、物理维修和建链分别为 2、2、4 秒。四卡从 Host 并行读回 24 GB，共享读带宽 4 GB/s，加载花 6 秒。隔离方案中，幸存域在检测后还需 10 秒调整成员，故障域从第 8 秒开始追赶，同代副本迁移假设耗时 6 秒。

| 合成方案 | 控制面 / s | 数据面 / s | 重叠 / s | 恢复总时延 / s | 作业全停 / s |
|---|---:|---:|---:|---:|---:|
| 全组重启，基线 | 8 | 6 | 0 | 14 | 14 |
| 全组重启，控制动作减半 | 5 | 6 | 0 | 11 | 11 |
| 全组重启，加载减半 | 8 | 3 | 0 | 11 | 11 |
| 域隔离，基线 | 12 | 6 | 4 | 14 | 12 |
| 域隔离，追赶减半 | 12 | 3 | 3 | 12 | 12 |

隔离方案中，追赶从故障后第 8 秒开始。迁移用时减半后，完成时刻从第 14 秒提前到第 11 秒，幸存域仍要等到第 12 秒才能继续。两组都在第 22 秒首次提交，但首批从 256 增至 512 token，完成 4,096 token 的工期从 112 秒缩短到 101 秒。比较工期时要核对降级步的 batch 和重新入组的步边界。

- **按步调参。** 独立研究的 `variants.<名称>.control_plane_factor` 缩放检测、换备、隔离、回退、检修、重调度、启动和建链。物理维修 `repair_s` 保持不变。`data_plane_factor` 缩放 `restore_s` 或 Host 加载用时。两者默认 1，可取非负数，与已有的 `recovery_time_factor` 相乘。后者也缩放物理维修。健康步、每步重分配和保存成本保持原配置。先核对 `trace_sha256` 一致，再按同一策略比较。
- **按算子调参。** 原生预训练在 `workload.training.pretrain.reliability` 下配置控制动作和 `operator_recovery: {}`。调整 `detect_s`、`reroute.switch_s` 或对应动作的 `restart_s`、`rebuild_s` 等。用状态分片、通信路径、有效带宽、启动时延与实际争用计算数据面，避免再填固定读回时延。用 `training_recovery_events.csv` 检查路径与字节。限制导出条数不会改变时延统计。[算子配置](training-reliability.md#算子级故障恢复)
- **汇报。** `training_reliability.csv` 和 `cases[].summary` 的 `control_plane_s_p50`、`data_plane_s_p95` 等列按所有试验中完成恢复的根因统计，查看 `recovery_observed` 和 `recovery_pending`。分位数不可直接相加。按故障类型看 `recovery_latency_by_fault.<名称>.<字段>` 的分位与 `pending_at_end`，每项独立统计已观测值。共享迁移或重叠故障保留逐根因时延，作业全停取试验的区间并集。报告另列首次有效提交与满编健康步开始 `full_throughput_at_s`。

## 用论文校准边界

以下工作用于选择观测点。随仓场景的数值均需按实际平台校准。[论文与公开实现的覆盖范围](../../../docs/training/training-recovery-survey.md#业界哪些工作能复用)

| 工作 | 应用到仿真时的判断 |
|---|---|
| [MCCL §6.2–6.3](https://arxiv.org/html/2610.17091v2) | 区分检测、调度合成和生效、旧流完成、新调度发流。旧调度可能继续运行。仓库的分块改道模拟在途续传，MCCL 的热切换以集合通信边界生效 |
| [RAPID-LLM §4、§6.2](https://arxiv.org/html/2512.19606v2) | 按依赖、计算、访存和链路争用验证改道后的完成时间。检测和进程管理另取控制日志 |
| [ResiHP §5–8](https://arxiv.org/html/2605.06374v2) | 拆分检测、重排规划、建组与状态迁移。每步检测器开销计入健康步。当前微批重分配按轮次估时，未自动搜索故障后的流水线调度 |
| [Chameleon §IV–V](https://arxiv.org/html/2508.21613v4) | 分开既有计划的切换、一次性权重迁移与新的通信依赖。910B 重配置总耗时只能对照同边界结果 |
| [ReCoVer §4.2、附录 C](https://arxiv.org/html/2605.11215v3) | 先确认成员、桶代号与快照，再计恢复复制、重新归约和提交。当前局部重试要求成员与快照存活 |
| [FT-HSDP §4、§6.1](https://arxiv.org/html/2602.00277v1) | 分列成员变更、同代追赶与步边界重入。[18 分钟对照](../../../examples/training_reliability_ft_hsdp.yaml)以 600 秒聚合恢复和 180 秒全停复核有效训练占比，420 秒是降级运行窗口。该例没有单独标定迁移时间 |

<!-- provenance: supernode-modeling/v1/8bceb8f752e053fc9d45bb5162e22f91 -->
