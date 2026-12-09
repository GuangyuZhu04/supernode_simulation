# 预训练故障、恢复与工期

以完成 `dataset_tokens × epochs` 个有效 token 的墙钟时间比较方案。每个优化步结束后进度才可提交，最后一步向上取整，净吞吐的分子只计目标预算内的 token。两次外部事件之间可批量推进优化步和完整检查点周期。

## 运行入口

```powershell
python -m supernode_sim validate examples/training_reliability_atlas950.yaml
python -m supernode_sim simulate examples/training_reliability_atlas950.yaml -o outputs/reliability/atlas950
python -m supernode_sim training-reliability examples/training_reliability_scaling.yaml -o outputs/reliability/scaling
python -m supernode_sim training-reliability examples/training_reliability_ft_hsdp.yaml -o outputs/reliability/ft_hsdp
python -m supernode_sim training-reliability examples/training_reliability_hsdp_batch.yaml -o outputs/reliability/hsdp_batch
python -m supernode_sim training-reliability examples/training_reliability_tiered.yaml -o outputs/reliability/tiered
python -m supernode_sim training-reliability examples/training_reliability_sdc.yaml -o outputs/reliability/sdc
```

- 原生场景在 `workload.training.pretrain.reliability` 填故障试验。健康步时、每步有效 token、并行组和链路直接来自当前配置。预留备卡时 `hardware.npu_count` 表示参与计算的卡，每个 SU 末尾另计预留位置。Web 可选“预训练故障 · Atlas 950 保护端口降速与掉卡”预设，或在高级 JSON 中编辑。[原生配置](../../../examples/training_reliability_atlas950.yaml)
- 规模研究的 `clusters` 填装机卡数、物理 SU 大小、每主机卡数、完整副本卡数、每副本每步 token、该规模的步时与来源。热备从装机预算中扣除，剩余位置按物理顺序组成完整副本。按部署的外层 DP 成员和 batch 约束选隔离策略。该入口使用给定的健康步时；要定位慢卡或链路降速在关键路径上的影响，使用原生训练图。规模示例的步时、故障率与维修时长均为假设。[规模配置](../../../examples/training_reliability_scaling.yaml)

## 故障日历

先把故障日志中的物理根因映射到受影响的 rank、完整状态副本和最后可信的训练进度。例如，同一次掉卡、通信超时和作业重启只注入一次。设备仍在线但变慢、通信挂起和更新已污染，需要不同的计时起点。[十类故障与恢复选路](training-faults.md)

| 输入 | 单位与含义 |
|---|---|
| `horizon_s`、`trials`、`seed` | 观察墙钟窗口、重复次数、伪随机种子。停机期间继续计时和采样 |
| `faults.<名称>.scope` | `card`、`host`、`su` 按其物理成员影响副本。命名的网络或计算资源组用 `link`、`compute`，整作业用 `job`，这三者的目标编号为 0 |
| `rate_per_unit_hour` | 每个物理单元每小时的独立泊松根因事件率。分母含装机备卡。每个命名计算或链路资源组算一个单元。默认仅执行显式注入 |
| `trace` | 每行含 `at_s`、`fault` 和从零起的物理 `target`。可填该条日志对应的 `detect_s`、`repair_s` 覆盖类别默认值。显式事件与随机事件叠加；静默污染只用显式注入的首次错误时刻 |
| `detect_s`、`repair_s` | 从故障到检测、从检测到该根因物理维修完成的时间，均为秒 |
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

原生训练按 `rank_order` 放置完整 PP 阶段，通过稠密及专家 FSDP 分片组归并共享状态的外层 DP 副本。一个物理 SU 可能横跨多个恢复单元。核对每个命中单元是否仍有完整的参数、优化器与数据状态。原生资源降速在原训练图与路由上重算代表步时，再折算步内进度。缩容对照用成员数和 batch 模型估计额外工作量；若新成员集合改变了拓扑或移除了慢卡，须对新布局单独校准步时。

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

并行传输 `n` 个等大分片的时延为 `max(S / 单 rank 有效带宽, n × S / 共享有效带宽)`。保存用 `d2h_Bps`、`aggregate_d2h_Bps`，恢复用 `h2d_Bps`、`aggregate_h2d_Bps`，省略共享上限时按每 rank 并发带宽计算。使用跨主机内存副本时，有效带宽应覆盖网络、Host DRAM 和 PCIe/HCCS 路径上的瓶颈。报告的 `checkpoint_profile.snapshot_bytes` 为一代逻辑分片的字节数，做内存容量规划时另计写入中的新一代及镜像份数。训练等待整代写完，更新检查点与游标是原子操作。副本隔离后从存活副本追平状态的开销仍可用 `isolate_s`、`restore_s` 配置。

正常的进程和作业重启假定至少有一套完整分片保存在故障域外或保持供电的 Host 内存。若全局断电会清空最后一套副本，在对应的 `job` 故障上设置 `destroys_host_checkpoint: true`。该试验记为 `unrecoverable`，可保留进度归零，物理故障日历继续到观测窗口结束。主机副本放置、同机缓存和跨机备份的具体实现可参照 Gemini 与 AITurbo。[Gemini，SOSP 2023](https://www.amazon.science/publications/gemini-fast-failure-recovery-in-distributed-training-with-in-memory-checkpoints) · [华为云 AITurbo](https://support.huaweicloud.com/usermanual-sfsturbo/sfsturbo_01_1001.html)

### 各阶段时延的公开依据

| 阶段 | 公开数据与示例取值 |
|---|---|
| 检测与 Step 回退 | ByteRobust 表 3 的巡检对 GPU 丢失为 10 s、NIC 崩溃为 30 s、OS 内核故障为 2 s。昇腾 MindCluster 描述了可修复 UCE 的进程内 Step 重试，其 3B 断点续训示例报告设备发现 <5 s、设备处理 <30 s。算例取瞬态检测 2 s、清除 4 s、回退控制 1 s 作为假设。重跑再使用场景步时。[ByteRobust 表 3](https://arxiv.org/html/2509.16293v1) · [MindCluster 恢复流程](https://www.hiascend.com/document/detail/zh/mindcluster/70rc1/clustersched/dlug/dl_resume_027.html) · [3B 测试口径](https://www.hiascend.com/document/detail/zh/mindcluster/70rc1/clustersched/dlug/dl_resume_104.html) |
| 进程启动、热切和建链 | TrainMover 图 15 的 GPT-5.12T MoE 消融中，全量和增量 CCL 分别约 51 s 和 7 s，冷启动基线 221 s 中预热约占 30%。示例借用 66 s 作新进程启动预热的估计，切换控制 2 s、原卡维修 600 s 单独设为假设。论文在 1,024 GPU 的整体停顿约 20 s，可作端到端对照。跨规模建链可另参考 Meta 定制 NCCL 在 16K 和 98K GPU 上的约 17 s 和 200 s，昇腾 HCCL 需要对应组网实测。[TrainMover §8.5](https://arxiv.org/html/2412.12636v3) · [FT-HSDP](https://arxiv.org/html/2602.00277v1) |
| 全局检修与重启 | 算例以 ByteRobust 表 6 中 InfiniBand 定向压力测试的 288 s 估算一次停机网络检查。TrainMover 表 1 的 8,192 GPU 作业平均停止清理 0.52 min、重调度 1.50 min、冷预热 1.80 min、NCCL 初始化 1.09 min。折算为 121.2 s 清理和调度、108 s 启动预热、65.4 s 建链。另有物理维修时，`repair_s` 只填检查以外的实际维修段。论文的远端检查点加载项由本场景的 Host 读回时间替换。[ByteRobust 表 6](https://arxiv.org/html/2509.16293v1) · [TrainMover 表 1](https://arxiv.org/html/2412.12636v3) |
| Host 保存与加载 | NVIDIA HGX 指南在单张 A100-SXM4-40GB 上用 32 MiB pinned buffer 测得 D2H 22,554.8 MB/s、H2D 22,865.7 MB/s。示例借用单卡值，并假设全局共享写带宽 65.536 TB/s、读带宽 32.768 TB/s。ByteRobust 表 8 报告 70B、2,048 卡的 Memory save 阻塞 1.84 s，异步优化后的阻塞为 0.04 s。异步阻塞与完整副本可读是两个测量终点。[HGX A100 带宽样例](https://docs.nvidia.com/datacenter/tesla/hgx-software-guide/index.html) · [ByteRobust §8.2.2](https://arxiv.org/html/2509.16293v1) |

随仓对照固定 8,192 个训练 rank、128 张备卡、20 s 步时以及同一条轨迹。以下两列分别回答“何时可以重跑”和“何时重新产出有效 token”。这些数值来自组合参数的仿真。[配置及逐项来源](../../../examples/training_reliability_tiered.yaml)

| 注入与动作 | 到状态就绪 | 到首次成功提交 |
|---|---:|---:|
| 训练瞬态故障，Step 回退 | 7.00 s | 27.00 s |
| 同一掉卡事件，热替换 | 129.35 s | 149.35 s |
| 同一掉卡事件，预启动热备 | 19.35 s | 39.35 s |
| 全局计划检修，从 Host 读回 8,192 个分片 | 584.60 s | 604.60 s |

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
