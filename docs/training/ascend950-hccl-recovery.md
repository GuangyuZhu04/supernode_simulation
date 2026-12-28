# Ascend 950 通信域如何恢复，仿真如何计时

[文档目录](../README.md) · [项目首页](../../README.md)

**进程重启后，先恢复通信能力，再迁回模型状态。** 对固定逻辑 rank 的训练，关键问题是全局域句柄是否仍可用、新进程能否拿到匹配的通信快照，以及哪些邻居需要重新建链。通信快照保存拓扑、配置和传输上下文，模型权重、优化器状态和梯度桶输入仍由各自的恢复机制负责。

## 源码中的几条路径

核对了 GitCode 上的 [HCCL 0550a18](https://gitcode.com/cann/hccl/blob/0550a18b358938f83e7b91e995a19a478863ce87/docs/zh/architecture/architecture-brief.md#L193) 和 [HCOMM b912712](https://gitcode.com/cann/hcomm/blob/b912712b6a3e45335e3af6518e3f674deb0cb249/version.cmake)。两者取自 master，构建文件均声明 9.3.0。HCCL 负责集合通信算子，通信域、拓扑与资源管理位于 HCOMM。下表区分公开接口、内部实现与仿真假设。

| 故障后保留的条件 | 上游处理 | 本次接入范围 |
|---|---|---|
| 成员、进程与原句柄仍有效，设备任务已中止 | 内部 [Suspend、Clean、Resume](https://gitcode.com/cann/hcomm/blob/b912712b6a3e45335e3af6518e3f674deb0cb249/src/coll_communicator_mgr/communicator/coll_comm.cc#L1612) 停止下发、清理并恢复通道和通知。950PR/DT 的 [HcclCommSuspend](https://gitcode.com/cann/hcomm/blob/b912712b6a3e45335e3af6518e3f674deb0cb249/docs/zh/api_ref/comm_mgr_c/HcclCommSuspend.md) 标为不支持，[HcclCommResume](https://gitcode.com/cann/hcomm/blob/b912712b6a3e45335e3af6518e3f674deb0cb249/docs/zh/api_ref/comm_mgr_c/HcclCommResume.md) 为预留接口，要求先中止设备任务、集群同步 | 保持现有整步重试和链路改道语义，不额外重建。没有模拟设备内部的逐通道 Resume |
| 全局域有效，只需更新一个子域 | [HcclCreateSubCommConfig](https://gitcode.com/cann/hccl/blob/0550a18b358938f83e7b91e995a19a478863ce87/docs/zh/user_guide/api_comm_impl.md#L200) 从全局域切分，省去建域时的 socket 建链和 rank 信息交换。[成员及顺序须一致，不能从子域继续切分](https://gitcode.com/cann/hcomm/blob/b912712b6a3e45335e3af6518e3f674deb0cb249/docs/zh/api_ref/comm_mgr_c/HcclCreateSubCommConfig.md#L57) | 命中在途 DP 梯度桶时，假设全局域有效，走 `subcomm`。可单列首次使用的通道准备时间 |
| 新进程具备完整的 Rank Table | 停止旧域调用，按需[销毁](https://gitcode.com/cann/hcomm/blob/b912712b6a3e45335e3af6518e3f674deb0cb249/docs/zh/api_ref/comm_mgr_c/HcclCommDestroy.md#L41)，[按表初始化](https://gitcode.com/cann/hcomm/blob/b912712b6a3e45335e3af6518e3f674deb0cb249/docs/zh/api_ref/comm_mgr_c/HcclCommInitClusterInfo.md)，再切分子域 | `rank_table_init`，从加载表开始估算。进程清理和重启沿用原动作耗时 |
| 新进程有可用的 Rank Table 通信快照及合法变更表 | 950 实现中的 [HcclSnapshotRecoverAllComms](https://gitcode.com/cann/hcomm/blob/b912712b6a3e45335e3af6518e3f674deb0cb249/src/legacy/ascend950/framework/entrance/op_base/op_base_v2.cc#L3093) | 显式提供 `snapshot` 后走 `rank_table_snapshot`，下文展开 |
| 需要改变成员数量或身份 | 950PR/DT 试验性 [Shrink](https://gitcode.com/cann/hcomm/blob/b912712b6a3e45335e3af6518e3f674deb0cb249/docs/zh/api_ref/comm_mgr_c/HcclCommShrink.md#L63) 和 [Grow](https://gitcode.com/cann/hcomm/blob/b912712b6a3e45335e3af6518e3f674deb0cb249/docs/zh/api_ref/comm_mgr_c/HcclCommGrow.md) 要求最新一代 rootInfo 父域且无在途操作。缩容压紧编号，扩容追加编号，必要时重选 root。新域独立持有资源，业务还要销毁旧域 | 未模拟。原槽换备保持逻辑 rank，HSDP 的 `batch_policy: shrink` 只改变训练批量。要支持真实扩缩容，还需重排并行组、迁移分片并维护新旧域代际 |

HCCL 的[算子协商回调](https://gitcode.com/cann/hccl/blob/0550a18b358938f83e7b91e995a19a478863ce87/src/ops/op_common/comm_negotiation.cc#L213)会尝试恢复协商子域，失败后清理，留待下次协商重建。这个行为只覆盖协商资源，不能推广成任意业务域都能自动恢复。

## 通信快照的恢复顺序

1. **故障前保存。** [HcclSnapshotGetBufSize](https://gitcode.com/cann/hcomm/blob/b912712b6a3e45335e3af6518e3f674deb0cb249/src/legacy/ascend950/framework/entrance/op_base/op_base_v2.cc#L3287) 生成全局域和子域静态、动态信息及 CCU 状态。[HcclSnapshotSave](https://gitcode.com/cann/hcomm/blob/b912712b6a3e45335e3af6518e3f674deb0cb249/src/legacy/ascend950/framework/entrance/op_base/op_base_v2.cc#L3017) 检查 step 和长度，写入长度、CRC 及数据。该实现注释限定 Rank Table 场景。
2. **读入并核验。** [ParseSnapshotToLocalBuff](https://gitcode.com/cann/hcomm/blob/b912712b6a3e45335e3af6518e3f674deb0cb249/src/legacy/ascend950/framework/fault_recovery/snap_shot_parse.cc#L77) 校验长度与 CRC，反序列化通信域、算子计数、邻接和 CCU 信息。恢复入口会拒绝在同一上下文未再次下发算子时重复恢复。
3. **更新物理映射。** [DiffRankUpdater](https://gitcode.com/cann/hcomm/blob/b912712b6a3e45335e3af6518e3f674deb0cb249/src/legacy/ascend950/framework/communicator/diff_rank_updater.cc#L161) 按网络第 0 层的实例 ID 分组。每组允许无变化、单备替换或整框替换，另需校验 rank 和本地设备标识。[整表检查](https://gitcode.com/cann/hcomm/blob/b912712b6a3e45335e3af6518e3f674deb0cb249/src/coll_communicator_mgr/rank_graph/rank_table_info/rank_table_info.cc#L89)还限制备份条目。仿真中的 SU 编号不足以证明这些条件成立。
4. **先全局域，后本进程的子域。** [RecoverComm、RecoverSubComm](https://gitcode.com/cann/hcomm/blob/b912712b6a3e45335e3af6518e3f674deb0cb249/src/legacy/ascend950/framework/communicator/communicator_impl.cc#L2381) 恢复执行配置、RankGraph 和资源管理器。每个进程依次处理自身子域，跳过已恢复的全局域。恢复后同名域可以复用句柄。
5. **恢复传输。** 每个域内的 [RecoverTransportData](https://gitcode.com/cann/hcomm/blob/b912712b6a3e45335e3af6518e3f674deb0cb249/src/legacy/ascend950/framework/communicator/communicator_impl.cc#L2693) 按快照保存的层次和邻居重新查找路径，恢复算子序号、step 和传输。[AICPU](https://gitcode.com/cann/hcomm/blob/b912712b6a3e45335e3af6518e3f674deb0cb249/src/legacy/ascend950/framework/service/coll_service_ai_cpu_impl.cc#L626) 涉及缓冲区、socket、RMA、Notify 和 transport。[CCU](https://gitcode.com/cann/hcomm/blob/b912712b6a3e45335e3af6518e3f674deb0cb249/src/legacy/ascend950/framework/device_mode/coll_service_device_mode.cpp#L256) 恢复通道上下文。[默认服务](https://gitcode.com/cann/hcomm/blob/b912712b6a3e45335e3af6518e3f674deb0cb249/src/legacy/ascend950/framework/service/coll_service_default_impl.cc#L214) 的该入口返回不支持。
6. **恢复 CCU 使用状态，等待就绪。** [WaitAllCommReady](https://gitcode.com/cann/hcomm/blob/b912712b6a3e45335e3af6518e3f674deb0cb249/src/legacy/ascend950/framework/entrance/op_base/op_base_v2.cc#L2912) 轮询本设备各域的传输状态，调用者等待线程退出。源码中的 10 秒是该轮询的超时上限。外层 join 没有直接传递线程返回值，不能据此推断上层回退规则或正常时延。

这三个快照符号在 [hccl_v2 导出表](https://gitcode.com/cann/hcomm/blob/b912712b6a3e45335e3af6518e3f674deb0cb249/src/legacy/ascend950/hccl_v2.map#L111) 中可见。公开 API 文档没有给出对应的稳定开发契约，[成功路径单测](https://gitcode.com/cann/hcomm/blob/b912712b6a3e45335e3af6518e3f674deb0cb249/test/legacy/ut/framework/interface/op_base/ut_op_base_v2.cc#L1665)替代了关键恢复调用。实际部署需另行确认版本、执行模式和框架支持。

## 仿真差距和计时方法

原来可指定固定 `rebuild_s`，或用[通用建组模型](../../skills/supernode-modeling/references/control-plane.md)按组人数估算递归倍增和元数据交换。后者会给快速切分的子域计入额外交换，也可能漏算全局拓扑恢复、通道恢复和最后的等待。偏差方向取决于具体路径。

新模型在 `policy.control_plane.communicator` 选择 `kind: hccl_950`，将相关动作的 `rebuild_s` 设为 0。未选择时原配置和计算方式保持不变。可直接打开[四卡配置](../../examples/training_reliability_hccl950.yaml)或 Web 预设“预训练故障 · Ascend 950 HCCL 通信域重建”。

| 计时量 | 取值方法 |
|---|---|
| 全局域 W | `world_init_s + world_size × world_per_rank_s`。逻辑全局域覆盖全部在役卡，即使只有一个进程需要恢复本地上下文 |
| 子域 S | `max_subcomms × subcomm_init_s`。每个恢复进程串行处理其子域，进程之间并行 |
| 传输 T | 单卡至少需要 `ceil(max_peers / parallel_peers)` 批。若配置了 `aggregate_parallel_pairs`，再与 `ceil(transport_pairs / aggregate_parallel_pairs)` 取较大值，乘以 `transport_batch_s` |
| 快照路径 | `snapshot.parse_s + snapshot.rank_table_update_s + W + S + T + snapshot.ccu_restore_s + wait_ready_s` |
| 冷建路径 | `rank_table_load_s + W + S + T + wait_ready_s`。省略 `snapshot` 即选择该路径 |
| 在途桶子域 | `subcomm_init_s + T + wait_ready_s`。仅按该桶的 DP 环计算，T 只计首次使用仍需准备的通道 |

[通信组索引](../../supernode_sim/control_groups.py)按有序成员去重。若训练图存在全员组，选其中一个代表全局域。否则隐含一个无额外传输的全局域。不同有序域分别计数，同域内反向发送、跨轮和跨层的相同邻接只算一次。局部恢复只取命中故障槽的组及与该槽相连的边。独立规模研究没有逐流图，按连续分组的环近似。两人环只有一个无向邻接对。

[重建模型](../../supernode_sim/hccl_recovery.py)把域内穿插的传输申请合并成单独的 T。各阶段取最忙进程并串行累加，隐含阶段间同步，可能高估不同进程能重叠的工作。邻接对是传输需求的代理，未逐层还原多路径、连接复用和 socket 报文。仅对已选择该模型的图建立邻接索引。

- 检测、告警、成员确认、维修与进程启动继续沿用[原控制流程](../../supernode_sim/control_plane.py)。在此基础上用重建完成时刻约束 Host 读回、同代副本迁移、专家回归和桶输入恢复。健康侧专家补算仍可提前开始。
- 换备后，仿真默认采用冷建。仅当本次换一张卡且已显式声明 `snapshot.verified_spare_mapping: true` 时按已验证的变更表估算。多卡同时换备保守走冷建，原因见 `hccl.fallback_reason`。预启动备卡全部接管时，已有的 `standby_rebuild_s` 覆盖整个计划。选备时计入这些成本差异，原地修复能更早完成时可保留备卡。以上为模拟器的策略选择。
- 只模拟成功路径，假设已备好合法表、兼容上下文及相符的 step。未计入健康期通信快照的生成与保存，未执行 CRC、真实 Rank Table 校验、设备超时重试或新旧句柄切换。原有算子级模式仍限原地恢复，物理换备在按步模式评估。

## 在同一故障轨迹上复跑

```powershell
python -m docs.examples.compare_hccl_recovery
```

[对照脚本](../examples/compare_hccl_recovery.py)固定四卡 DP 2 × TP 2、256 个有效 token 和 25、28 μs 两次故障，只替换建组模型。输出为 `outputs/hccl950/comparison.csv` 及三个方案各自的 `report.md`。以下均为合成时间，单位 μs。

| 方案 | 每次重建 | 首次故障的通信就绪时刻 | 首次状态加载完毕时刻 | 两次故障合计全停 | 工期 |
|---|---:|---:|---:|---:|---:|
| 原通用模型 | 10 | 82 | 97.226 | 125.452 | 1583.481 |
| Rank Table 冷建 | 19 | 91 | 106.226 | 143.452 | 1601.481 |
| Rank Table 快照恢复 | 10.5 | 82.5 | 97.726 | 126.452 | 1584.481 |

首次掉卡涉及一个恢复进程、两个双人子域、两个邻接对。进程在 72 μs 就绪。快照路径用时为 2 + 1 + 2 + 2 + 2 + 0.5 + 1 = 10.5 μs。两次读回各占约 15.226 μs，第二次恢复等待第一次读回完成。相对冷建，两次各少 8.5 μs，工期缩短 17 μs。若同一训练窗口的通信快照保存额外暴露超过 17 μs，示例中的收益就会抵消。

## 共享建链资源对大规模恢复的影响

同一命令还会生成 `outputs/hccl950/scaling/input.json` 及 `training_reliability.csv`。复用[规模研究](../../examples/training_reliability_control_scaling.yaml)的单卡退出轨迹和三套连续通信组（8、1,024、8,192 卡），每组按环估算。对照只有单卡并发限制的 `per_rank` 与一次恢复最多同时准备 128 个邻接对的 `shared`。下表仅列通信重建部分，单位 ms。

| 在役卡 | 全组恢复的邻接对数 | 全组恢复，仅限单卡 | 全组恢复，加共享上限 | 单进程恢复，加共享上限 |
|---:|---:|---:|---:|---:|
| 16,384 | 49,152 | 4.1105 | 4.8725 | 4.1105 |
| 98,304 | 294,912 | 24.5905 | 29.1925 | 24.5905 |
| 196,608 | 589,824 | 49.1665 | 58.3765 | 49.1665 |

每个进程都要处理同样大小的全局拓扑和三个本地子域。只限单卡时，全体并发恢复和单进程恢复都需要 3 批传输准备。增加共享上限后，196,608 卡全组恢复需要 4,608 批，单进程只需处理 6 个邻接对，仍为 3 批。这里的并发数、线性拓扑成本和批耗时都是敏感性分析假设，不能外推为 950 实测性能。

**核对与校准。** 在 `training_reliability.json` 查看 `cases[].first_trial_incidents[].control_detail.hccl.stages`。每项的 `duration_s` 是计划时长，`completed_at_s` 是仿真时钟上的完成时刻，窗口内未完成为 `null`。用 `training_recovery_events.csv` 的 `restore` 起点核对 `communication_ready_at_s`。分位在 `training_reliability.csv` 的 `control_hccl_*_s_p50/p95`，只计已完成阶段。实际标定应采集同一时钟上的进程就绪、快照解析、全局域及各子域恢复、传输批次、等待开始和首个可用算子的时刻。分开拟合域规模与邻居数，只把尚未覆盖的等待计入 `wait_ready_s`。
