# 训练故障恢复仿真能细到哪个算子？

[文档目录](../README.md) · [项目首页](../../README.md)

调研截止 2026-12-14 · 对照仓库版本 `97a47fb` · 以分布式预训练为主，另列推理侧对照

当前版本支持的故障、恢复条件和命令见[预训练故障与故障恢复使用指南](training-fault-recovery.md)。本文保留调研时的版本及原型实验，便于追溯设计依据。

> **实现更新**　现已提供原生预训练 `operator_recovery` 模式。它按事件计算硬故障作废量、Host 保存和加载、整步重放及短时降速，并可[按已确认分块在备路续传](../../skills/supernode-modeling/references/training-reliability.md#集合通信分块重传与改道)，保留原有按步模式。下文的代码调研和独立原型用于解释演进依据。正式用法见[算子级故障恢复](../../skills/supernode-modeling/references/training-reliability.md#算子级故障恢复)与[四卡配置](../../examples/training_reliability_operators.yaml)。

**可以分段做到。** 对慢链路和集合通信改道，已有工具能输出算子依赖、逐流字节和时延。对掉卡后的状态恢复和重算，已有工作能推演分片迁移、微批调度或梯度桶回退。此次核查未找到一个可直接运行的通用开源实现，能在同一条训练故障轨迹上同时给出在途工作损失、状态恢复路径、重算 FLOP 与 HBM 字节，以及下一次有效更新的提交时刻。

调研基线版本已经能运行训练算子图，并能在长时间窗口里比较恢复策略。**默认模式下，两者的接口只传代表步时等汇总信息。** 建议保留长时间仿真，在故障前后几步调用事件引擎。下文的[四卡实验](#四卡实验)用现有接口验证了其中两段。

| 要回答的问题 | 当前可用的办法 | 读结果时的限制 |
|---|---|---|
| 十万卡训练多久完成，哪种恢复策略损失小？ | 本仓库 `training-reliability` 复用同一故障轨迹，比较净吞吐、工期和损失卡时 | 代表步时和阶段时长决定结果 |
| 某个端口降速 2 μs，是否拖慢正在跑的 AllReduce？ | `operator_recovery` 与 `bandwidth_schedules` 均可区分通信启动和传输阶段 | 默认故障日历在步内按完成比例推进 |
| 故障后哪些分块要改道，哪张网卡会更忙？ | MCCL 的 SimAI 扩展可对照两套通信调度，R2CC 提供真实端口计数 | 本仓库的 `link` 默认保持原路，显式拓扑可指定备路，见[四卡对照](../examples/compare_link_recovery.py) |
| 丢一张卡究竟多读写多少数据、多重算哪些算子？ | 正式模式和下文原型分别计量中断前的作废工作、快照读回和整步重放 | 原型只支持安全截点。正式模式支持步中截断，仍需一致快照，暂不支持选择性重放 |

## 原有按步仿真方式

### 从训练图到故障日历

```mermaid
flowchart LR
    A["原生训练图"] --> B["健康步时"]
    A --> C["按降速资源组合重新调度原图"]
    C --> D["降级代表步时"]
    B --> E["按优化步推进训练进度"]
    D --> E
    F["规模研究给定步时"] --> E
    G["物理故障轨迹和 rank 放置"] --> H["隔离、换备、回滚和就绪时刻"]
    H --> E
    E --> I["提交、净 token、停顿和工期"]
```

| 入口 | 步时与故障的衔接 | 代码与样例 |
|---|---|---|
| 原生 `simulate` | 在 `workload.training.pretrain.reliability` 配置。先调度训练图，再把平均步时、每步有效 token、恢复域传给可靠性试验。目标为 `dataset_tokens × epochs` | [入口](../../supernode_sim/analysis.py#L405-L421) · [放置与步时](../../supernode_sim/training_reliability.py#L145-L243) · [四卡配置](../../examples/training_reliability_atlas950.yaml) |
| 独立 `training-reliability` | 输入每种集群的 `step_time_s`、完整副本大小和每副本产出，对比策略和敏感性。缺少训练图，配置校验拒绝 `compute`、`link` 降速 | [校验](../../supernode_sim/training_reliability.py#L19-L58) · [运行](../../supernode_sim/training_reliability.py#L246-L258) · [规模研究](../../examples/training_reliability_scaling.yaml) |
| `training-weak-study` | 各布局提供健康和网络降级步时，复用同一试验器。按保留 token 折算有效训练时间占比（TTR），再乘健康 MFU 得 Effective MFU | [弱扩展恢复计算](../../supernode_sim/case_studies/weak_scaling/recovery.py#L53-L118) |

1. **生成故障。** [故障日历](../../supernode_sim/reliability.py#L54-L94)合并显式 `trace` 和按物理单元独立采样的泊松事件。卡、主机、超节点（SU）、作业分别用 `card/host/su/job`，算力和带宽资源用 `compute/link`。停机时物理日历继续。设备故障率分母含备卡。原生配置在参训卡外加备卡，独立研究从装机预算中扣备卡。
2. **确定影响范围。** 原生路径先按 `rank_order` 映射物理位置，把共享稠密或专家 FSDP 分片的外层 DP 成员合并为恢复域。单卡损坏、失去一份完整训练状态、整个 DP 组不能提交，是三个不同的范围。
3. **降速仍可训练。** 原生路径按受影响资源的最低剩余比例缩容，保留原图、算法和路由，缓存各故障组合的平均步时。若原来已完成优化步的比例为 `p`，[剩余时间](../../supernode_sim/reliability.py#L171-L202)按 `(1 − p) × 新步时` 推进。没有记录此刻哪个分块已到达。
4. **硬故障中止或隔离。** [恢复控制](../../supernode_sim/reliability.py#L287-L510)跟踪设备修复、同 SU 备卡、不可用域和训练屏障。[进度管理](../../supernode_sim/reliability.py#L150-L202)只在优化步结束提交。同步检查点写完才替换可恢复版本，写到一半中断不能使用新版本。

**算子粒度也取决于配置。** 提供 `model.architecture` 才能按组件与形状建图，否则沿用较粗的层级预算。[本地计算算子细化](../../supernode_sim/operator_trace.py#L192-L218)可在匹配 `hardware.kernel_traces` 后继续拆分。本文示例的 GQA 是一个建模组件，不能据其时长推断内部每个设备 kernel 的执行时间。

### 恢复策略怎样计时

| 策略 | 保留什么、重做什么 | 时延怎么算 |
|---|---|---|
| `global_restart` | 全组退回最近完整检查点，丢弃未提交步 | 等设备可用，加建链和状态加载。就绪后再按当时的步时重跑 |
| `local_spare` | 同 SU 可用备卡与原地修复择快，仍全组回滚 | 检测、切换或维修、建链、加载。换卡并不自动减少加载范围 |
| `replica_isolation` | 未提交步作废。可等全员、重分微批保持 batch，或减小 batch。全部恢复域都受损时全局回退 | `wait_for_all` 等待，`fixed_reshuffle` 按最忙域轮数加时，`shrink` 减每步 token。当前不重建缩容后的算子图 |
| `tiered` | 按根因选 `step_retry`、`process_restart`、`global_maintenance`、`trusted_rollback` | 逐事件记录检测、控制等待、切换、回退、启动、建链、Host 加载。建链等来自配置秒数，单次就绪后另跑训练步 |

- **整步或局部读回。** `step_retry` 可保留驻留状态，重跑完整优化步。进程可原地重启、热替换或切换预启动热备。需读 Host 时，若幸存者已比最后完成的快照多提交了若干步，则全组读同一代。对等长分片 `S = 权重字节 + 其他状态字节`，并发读写 `n` 份时，[时延](../../supernode_sim/config.py#L880-L899)为 `max(S / 单卡有效带宽, nS / 共享有效带宽)`，未设共享限额时只取第一项。保存用 D2H，加载用 H2D。分级事件的 `host_restore_bytes` 是逻辑读量，无法据此区分本机、跨机或逐跳流量。
- **缩容。** 原有 `D` 个等大域、每域 `m` 轮，剩 `d` 个健康域。固定批量时最忙域执行 `ceil(Dm/d)` 轮，增加 `健康步时 × 可重分比例 × (ceil(Dm/d)/m − 1) + 重分开销`。缩小批量时每步贡献变为原来的 `d/D`。修复的域在步边界加入。[公式实现](../../supernode_sim/reliability.py#L518-L533) · [12 域算例](../../examples/training_reliability_hsdp_batch.yaml)
- **静默数据损坏（SDC）。** 从首次污染到告警仍可训练和保存。隔离后回到首次污染前最近可信代，重叠污染的回滚只计一次。观察期结束尚未告警时单列待回滚 token。若作业事故摧毁最后一份 Host 快照，可标为不可恢复。[实现](../../supernode_sim/reliability.py#L397-L466) · [配置](../../examples/training_reliability_sdc.yaml)

### 哪些时间可以直接读

`training_reliability.json` 的 `cases[].first_trial_incidents` 是首条试验的逐事件记录。对比相同装机拓扑和故障率下的策略，可先核对 `trials[].trace_sha256` 是否一致。`*_due_s` 是计划时间，`*_at_s` 是观察到的绝对时刻，减去 `at_s` 得故障后经过的秒数。优先分别看这四个终点。

| 字段 | 含义 |
|---|---|
| `training_runnable_at_s` | 可以继续推进训练，允许处于降级状态 |
| `first_commit_at_s` | 故障后首次成功提交。回滚较深时，进度仍可能落后于故障前 |
| `full_capacity_at_s` | 影响训练的资源与恢复条件就绪 |
| `full_throughput_at_s` | 首个满编健康步的开始时刻，可能早于该步提交 |

整场全停取 `global_stall_s`，重叠停顿按墙钟并集计。`rollback_tokens` 是已提交后回退的量，`discarded_partial_token_equivalent` 只是未完成步的进度折算，二者都不能直接换算成 FLOP 或链路字节。工期分位对未完工试验保留其排序位置，可能为 `null`。恢复分位只统计已观测值，同时查看 `pending_at_end`。[时间与进度](../../supernode_sim/reliability.py#L548-L713) · [分位汇总](../../supernode_sim/training_reliability.py#L61-L141)

**原样复跑。** 以下均为随仓参数下的仿真结果，GB、TB 按十进制。四卡与 8,192 卡是两个独立算例。

- [四卡原生场景](../../examples/training_reliability_atlas950.yaml)中，健康代表步为 716.514 μs，端口半速后为 1,382.114 μs。0.18 s 掉卡，全停 1.000 s，已提交的 3,200 token 回滚，另丢弃 48.63 个未提交 token 等价量。完成 131,072 token 用时 1.986059 s。原生 `events.csv` 仍是两个基准训练步，不能直接加总成整场故障流量。
- [8,192 卡分级场景](../../examples/training_reliability_tiered.yaml)中，同一掉卡事件的热替换、预启动热备都读 8 GB。分别经过 129.35 s 和 19.35 s 可以重跑，首次提交分别在 149.35 s 和 39.35 s。全局检修读回 65.536 TB，就绪和首次提交分别为 584.60 s 和 604.60 s。两者相差的 20 s 来自给定步时。

## 四卡实验

运行[独立示例](../examples/recovery_probe.py)即可复核。基于四卡合成场景，固定 DP=2、TP=2、每主机两卡、一个优化步 128 token，移除原故障轨迹和周期保存。这些微秒数不能当作 Atlas 950 实测。

### 1. 相同的短故障落在不同算子阶段

把 `cpu0.nic.tx/rx` 从 100 MB/s 降到 50 MB/s，持续 2 μs。分别用故障日历与 `hardware.bandwidth_schedules` 跑一次，不叠加两种设置。无故障基准为 716.514433 μs。

| 半速窗口，μs | 命中第一轮 GQA 的 TP 通信 | 故障日历步时，μs | 逐事件步时，μs | 逐事件额外时延，μs |
|---|---|---:|---:|---:|
| [1, 3) | 启动阶段 | 717.477595 | 716.514433 | 0 |
| [30, 32) | 有效传输 | 717.477595 | 717.514433 | 1 |

首轮 ReduceScatter 约在 0.024875 μs 启动，先花 4 μs 建立传输。第一段限速结束时还没传数据。第二段限速正好少提供 1 μs 的满速服务。[事件引擎](../../supernode_sim/engine.py#L262-L420)会在带宽变化时重新分配服务率。对只持续几个算子的抖动，注入位置和持续时间同样重要。

### 2. 读回状态后重放整步

假定本机 Host 已有同一代权重、主权重和 Adam 两个矩，幸存卡仍保留有效状态。按图中初始分配计算每卡 719,488 B，给待恢复卡各加一条本机 H2D 传输，全部读完再开始训练。以无需读回的健康步为对照。未计检测、进程启动、建链、写快照、数据游标及随机数状态恢复等成本。

| 读回卡数 | H2D 字节 | 加载关键路径，μs | 整步，μs | 总时长，μs | HBM 读写合计，B |
|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 0 | 716.514433 | 716.514433 | 10,449,408 |
| 1 | 719,488 | 15.225882 | 716.514433 | 731.740315 | 11,168,896 |
| 4 | 2,877,952 | 28.451765 | 716.514433 | 744.966198 | 13,327,360 |

四卡按两台主机并行加载，每台的两卡争用同一个 54.4 GB/s 的 Host 发送端口。因此四卡加载的耗时约为单卡的 1.87 倍。三组训练步的全机计算量都是 61,462,016 FLOP，TP 和 DP 发送合计 544,256 B，按物理路径逐跳累加为 943,616 B。读回只增加 H2D 和访存工作，本例没有跨机搬运快照。

### 3. 一次中断到底多做了多少工作

选健康步第 87 μs 作为中断点，假设物理卡 0 要重新加载，所有卡同时丢弃未提交步。此时 GQA 的四条 ReduceScatter 传输已完成，随后四条 AllGather 还在启动，均未传数据。把已消耗的这段工作和上一节单卡读回、整步重放接起来。下表是全机合计，字节按不同资源分别统计。

| 工作段 | NPU FLOP | HBM 字节 | SU/SO 发送字节 | SU/SO 逐跳字节 | H2D 字节 | 墙钟 μs |
|---|---:|---:|---:|---:|---:|---:|
| 已作废的工作 | 4,300,800 | 331,264 | 16,384 | 65,536 | 0 | 87.000000 |
| 单卡状态加载 | 0 | 719,488 | 0 | 0 | 719,488 | 15.225882 |
| 成功重跑的整步 | 61,462,016 | 10,449,408 | 544,256 | 943,616 | 0 | 716.514433 |
| **比健康提交同一步净增加** | **4,300,800** | **1,050,752** | **16,384** | **65,536** | **719,488** | **102.225882** |

从故障发生到提交为 **731.740315 μs**，从第一次开步到成功提交为 **818.740315 μs**。健康对照本来就要跑一次完整步，算净增量时要扣除它。这里的 16,384 B 来自 4 条 4,096 B 的传输，每条跨 4 跳。HBM、H2D 和网络是不同观察位置，同一份数据可出现在多列，切勿相加当总网络流量。

**原型的适用边界。** 独立脚本只在跨截点事件仍处于启动阶段时拼接轨迹。正式模式调用 `simulate(..., stop_at_s=t)`，能在实际传输或计算期间按各调度区间的服务率截断。新示例在 30 μs 中断，四条 ReduceScatter 共发送 5,195.03 B，可与这里 87 μs 的截点对照。

## 业界哪些工作能复用

核查时区分故障注入位置、恢复决策方式、仿真输出和外部输入。资料来自 arXiv 论文原文、作者仓库和公开实验日志，重点覆盖 2025–2026 年。以核查的版本为准，预印本按论文报告的范围使用。本次仅核查外部论文、代码和作者数据，未编译复测这些外部工具。

### 有故障或重配置仿真实验的工作

| 工作与证据 | 细到哪一层 | 能回答什么，缺什么 |
|---|---|---|
| **[MCCL](https://arxiv.org/html/2610.17091v2) · CoNEXT 2026**，[SimAI 扩展 E1–E4](https://github.com/NetMeasurements-Team/SimAI/blob/3808dd2e0a2dc9d17b4e22a2cad5653061419102/ARTIFACT.md#L21-L62) | 集合通信 → 分块、通道、依赖、RDMA 流。可选 [CSV 记录](https://github.com/NetMeasurements-Team/SimAI/blob/3808dd2e0a2dc9d17b4e22a2cad5653061419102/astra-sim-alibabacloud/astra-sim/system/collective/CollectiveGraph.cc#L89-L160)含源、目的、`flow_size` 和从提交到确认的六个时间戳 | **最适合校验故障后流量改道**。E2/E3 有 16 GPU AllGather、AllToAll 的受损链路和调度对照。E4 给出 128 GPU 的一个 DeepSeek-671B 流水段基线。公开件不含调度合成器、训练负载的 MCCL 优化调度和硬件热切换。论文 §6.3 假设及时收到故障通知 |
| **[RAPID-LLM v2](https://arxiv.org/html/2512.19606v2) · §4、§6.2**，[能力限制](https://github.com/nanocad-lab/Rapid-LLM/blob/339ef6ab9fe9b38df3e1d1674ef55121792aa421/README.md#L221-L264) | 每 GPU 的算子级 Chakra 图，GEMM 计算与存储层次流量、集合通信、拥塞与绕路 | **最适合校验受损网络上的训练步**。故障链路限 AstraSim 分层或展平模式，硬断链限稠密模型的二维拓扑，MoE 故障链路不支持。没有证据表明可自动生成进程换备、检查点读回与重放图 |
| **[R2CC](https://arxiv.org/html/2512.25059v2) · §4、§5、§7.2**，[实验代码](https://github.com/r2cc-project/R2CC/tree/e93425b7fc77141f1b63491de1578c4484693e77) | 通信库处理在途分块迁移，再调整后续调度。论文以 SimAI 比较 32–1,024 GPU 规模下的迭代开销 | 适合区分故障当轮和改道后的稳态。前提是 GPU 仍可用、跨机网络有备用路径。实机的在途修复协议和大规模仿真的时延结果需分开看 |
| **[OptCC](https://arxiv.org/html/2606.01680v1) · 2026-06** | 受损带宽下的分阶段流水 AllReduce，以 SimAI/ns-3 比较线上传输和完成时间 | 可校验特定集合通信的带宽下界与调度，未覆盖训练状态丢失。图 20 的空心点为估计值 |
| **[ResiHP](https://arxiv.org/html/2605.06374v2) · §5.2、§6** | 流水段内按微批拆前向、激活梯度、权重梯度，加入 P2P 和设备依赖。预测慢卡与掉卡后的迁移、内存可行性 | **适合补足缩容后的计算调度**。能指出哪些工作转给了哪个阶段，细度到计算块。不能直接据此得到每个矩阵核的 HBM 读写 |
| **[Chameleon](https://arxiv.org/html/2508.21613v4) · §IV–V** | 按模型层匹配迁移，重建非对称 DP 的 AllReduce 依赖，对比动态并行和数据改道。含 32 张昇腾 910B 实机及事件仿真 | **适合昇腾重配置建模**。图 4 示例的 AllReduce 从 4 次变成 6 次。图 11 单机 8 卡、DP4/PP2、16 层的迁移优化将恢复从 11.2 s 降至 8.2 s。依赖可用的状态冗余，不能外推到 950DT |
| **[LiveR](https://arxiv.org/html/2605.22014v1) · §4.1、§4.6、§6.7** | 逐层流式重分片、通信域切换。SimPy 仿真用 NCCL AllToAll、P2P 带宽及进程和 TCP 初始化测量校准 | 适合提前预警的弹性伸缩，搬迁期间原设备要在线。突然断电丢失源数据时仍需其他检查点 |
| **[Leto](https://arxiv.org/html/2610.00687v1) · 2026-10，附录 C** | 实机原地恢复，仿真对流水段、梯度桶及重叠建模 | 只要硬件仍可用，可考虑保留状态、预初始化。仿真中的恢复仍用 `T检测 + T初始化 + 损失迭代数 × 有效迭代时长`，细致的正常训练模型没有自动给出恢复算子流量 |
| **[SPARe](https://arxiv.org/html/2603.00357v3) · §5**，[计算与通信代码](https://github.com/padsysl/SPARe/blob/acf2e51bab37a53d83a948841bcd4e600d6c512c/src/SPARe_DES.cpp#L675-L727) | 离散事件模拟重排、失败的 AllReduce、局部重试与全局回退 | 前反向合并为一次 FLOP 工作，AllReduce 用时间参数。[局部](https://github.com/padsysl/SPARe/blob/acf2e51bab37a53d83a948841bcd4e600d6c512c/src/SPARe_DES.cpp#L1025-L1028)与[全局](https://github.com/padsysl/SPARe/blob/acf2e51bab37a53d83a948841bcd4e600d6c512c/src/SPARe_DES.cpp#L516-L535)恢复均有设定的等待时间。适合作业级策略对标 |
| **[AIReSim](https://github.com/karthikp-ubc/airesim) · DSN 2026** | 服务器失效、诊断、调度、备机池与维修队列 | 适合改进备机耗尽和维修资源模型。[恢复加载用超时事件](https://github.com/karthikp-ubc/airesim/blob/ae7b0d0bb58a1a32ef09c08768890e2e3269a317/airesim/simulator.py#L315-L317)，不提供训练算子账目 |

**直接可用的通信校验数据。** [R2CC 实验 02 的同一份实机日志](https://github.com/r2cc-project/R2CC/blob/e93425b7fc77141f1b63491de1578c4484693e77/examples/cloudlab_r7525/logs/02.hot_repair_to_r2cc_allreduce.log#L65-L79)同时记录了 6 个 rank 的 AllReduce 测试用时和故障节点三个端口的接收计数。这里沿用日志的 MB 标记。

| 同一测试的轮次 | 轮次时间，ms | mlx5_0 RX | mlx5_2 RX | mlx5_3 RX |
|---|---:|---:|---:|---:|
| 2，故障前 | 2,033 | 2,406 | 2,312 | 2,312 |
| 3，传输中断开第二个端口 | 2,974 | 3,184 | 1,566 | 2,312 |
| 5，已采用新调度 | 2,824 | 3,129 | 0 | 3,005 |

故障当轮仍完成了校验，随后故障口流量归零，其他端口流量上升。只把聚合带宽打折，无法复现这三个端口上的流量变化。这里的毫秒数包含实际测试条件，不能用第 3 轮减第 2 轮直接标定纯检测时延。端口接收计数也不能当成逻辑张量大小。

### 用真实系统确定重放边界

| 工作 | 可带回本仓库的恢复规则 |
|---|---|
| [FlashRecovery §III-E、表 III](https://arxiv.org/html/2509.03047v1) | 昇腾实机以优化器前屏障区分前反向故障与更新中故障。前者重做当前步，后者在协议保证健康副本完成更新时可复制新状态，从下一步继续。表中重算项采用平均半步估算 |
| [ReCoVer §4.2、附录 C](https://arxiv.org/html/2605.11215v3) · [代码](https://github.com/alvin-zyl/ReCoVer#failure-injection) | 每个梯度桶保存归约前快照和通信组代号。成员变化后只恢复受影响桶，再归约或与补算微批重叠。项目称作 failure simulator 的模块按计划终止真实进程，不能据此宣称获得虚拟算子耗时 |
| [FT-HSDP §4.2–4.4](https://arxiv.org/html/2602.00277v1) | 健康域可先继续训练。恢复域从同代健康副本追赶，源卡写到 Host，再经 HTTP 拉取，数据游标独立恢复，在步边界重新加入。要核对是否真的与训练网络隔离 |
| [PHOENIX 图 10–11](https://arxiv.org/html/2607.01646v2) | 热替换要把建链与状态读回分开。论文弱扩展从 32 到 512 GPU，恢复从 17.1 s 到 29.8 s，主导项是通信域重建。跨硬件部署需重测 |
| [Lazarus §6.7](https://arxiv.org/html/2407.04656) | MoE 先确认专家副本存活与路由分布，再评估重排后的负载。论文用专家路由轨迹做规模仿真，报告任务完成时间，未给出任意故障的逐核恢复账目 |

**2026 年 12 月的相关进展。** [MGraph](https://arxiv.org/abs/2612.11421) 把流水、算子、内核轨迹映射到同一依赖图，可借用来关联故障前后的时钟与关键路径。[PRISM](https://arxiv.org/html/2612.06953v1) 按 TP、PP、DP 分别考虑故障后的流控、路径和队列对（QP）迁移顺序，公开验证为单机四卡及分析，万卡 SimAI 仿真列在后续工作。[vCheck](https://arxiv.org/html/2612.15803v1) 关注检查点恢复的一致性，可用于定义可信代约束。这三项分别解决归因、网络策略和正确性问题。

**推理侧对照。** [LUMEN §5、§6.3](https://arxiv.org/html/2606.17787v1) 在 Vidur 上扩展故障状态机、请求重派、KV 副本放置和按带宽估计的加载时延，用 TTFT、TPOT、恢复时间评价，并另有 SGLang 原型。适合比较“读 KV 和重新 prefill”，这些能力属于该扩展，训练的梯度与优化器一致性还要另建。

## 演进路线与验收标准

**已接入整步重放、备路分块续传和 DP 梯度桶局部重试。** 进程掉线用 `process_restart` 读回训练状态。若只有归约发生瞬态错误、原组和 HBM 快照仍然有效，则可用 [`gradient_bucket_retry`](../../skills/supernode-modeling/references/training-reliability.md#dp-梯度桶局部重试) 重做受损桶。[对照脚本](../examples/compare_bucket_recovery.py)同时比较保护成本、整步重跑和是否允许反向计算重叠。

**掉卡后的同代状态迁移与专家补算。** [`replica_restart`](../../skills/supernode-modeling/references/training-reliability.md#hsdp-副本迁移与-moe-专家分区补算)分别选择稠密与专家状态来源。打开 `expert_replay` 时提前镜像活跃上下文，允许在同一专家分区的副本上补做中断的前向核。[九组对照](../examples/compare_replica_recovery.py)展示了只看重算量的风险。四卡示例中，补算减少了额外 FLOP，镜像和上下文回传的成本却让工期变长。

1. **保留长时间日历，在故障附近展开执行。** 无故障区间继续批量推进。接近故障时从上一个已知一致边界重放，按[引擎中每段的进度增量](../../supernode_sim/engine.py#L377-L419)累计 `work × progress`。只在启动阶段的事件记启动时间和零已传字节。一般硬失效要取消事件并释放资源，[容量日程](../../supernode_sim/core.py#L30-L37)要求正值，不能用零带宽代替中止。
2. **明确什么已失效。** 对每次尝试记录步号、微批、rank、算子、分片版本、通信组代号和分块完成情况。只有同代权重、优化器、随机数和数据游标可用，且聚合不会重复累加，才能跳过某段计算。缺少证据时回退到完整步或可信快照。SDC 另需记录首次污染与检出，不能从报警点才开始算作废工作。
3. **把搬运和重算放进一张图。** 用[拓扑传输](../../supernode_sim/topology.py#L549-L662)表达本地 H2D、远端读回、健康副本 D2H 和跨机搬运，共享端口、HBM 与 Host DRAM。重放沿用[训练图](../../supernode_sim/analysis.py#L62-L125)对应的前向、反向、聚合与优化器节点。变更成员时重建并行组和路径。已显式调度的搬运要替代相应 `restore_s` 或带宽公式。控制面暂无轨迹时保留可校准的阶段时间。
4. **从整步扩展到局部恢复。** 已实现原路降速与未确认分块改道对照，后续可研究重新选择集合通信调度。掉卡后再对照整步重跑、梯度桶恢复、微批迁移。优先选 GQA 的 TP AllReduce、DP 梯度归约、MoE dispatch/combine 各一个截点，分别检查部分接收、已累加、优化器已提交三种状态。

| 需要交付的指标 | 建议记录方式 | 验收方法 |
|---|---|---|
| 额外计算与访存 | 按 rank、算子和尝试记录实际 FLOP、HBM 读写量、Host DRAM 字节。将作废、状态准备、重放和有效计算分列 | 同一 token 预算、同一批次语义下，净增量等于故障执行总量减健康总量。另标 batch 或样本集合变化 |
| 额外通信 | 按源、目的、通信组、分块、重试次数和路径分列发送字节、逐跳字节、各端口 TX/RX、H2D/D2H。按时间窗汇总成 B/s | 零故障时对齐[现有训练通信统计](../../supernode_sim/training_accounting.py#L63-L122)。故障时区分已发未确认、实际重传和接收端有效数据 |
| 暴露时延 | 记录故障、检测、可重跑、首次提交、恢复满速、重新达到故障前进度的时间。追平指再次达到故障前有效 token 高水位 | 用实际依赖和资源等待决定完成时刻。重叠搬运与计算看关键路径，不能累加所有算子历时 |
| 校准 | 对齐设备算子起止、HCCL 序号及成员、网卡计数、H2D/D2H 日志、检查点完成代号与 optimizer 提交时刻 | 留出一组未参与拟合的故障位置，分别核验重放集合、每端口字节、故障当步与后续健康步时延 |

## 复跑与阅读顺序

在仓库根目录运行，使用项目 Python 环境。第一组复跑原有功能，第二组只运行本文的独立实验，默认向标准输出写 JSON。

```powershell
python -m supernode_sim validate examples/training_reliability_atlas950.yaml
python -m supernode_sim simulate examples/training_reliability_atlas950.yaml -o outputs/recovery/atlas950
python -m supernode_sim training-reliability examples/training_reliability_tiered.yaml -o outputs/recovery/tiered

python -m docs.examples.recovery_probe
python -m docs.examples.recovery_probe --events
```

在 `one_rank_interruption.events` 中按 `attempt` 区分作废、状态加载与重放。同名事件跨尝试会重复出现。当前示例有 22 个作废段事件（含 4 个启动中取消的通信）、1 个加载和 191 个重放事件，含零时长标记。前两个实验的汇总分别在 `throttle` 和 `restore_and_replay`。

更多配置见[故障分类与恢复条件](../../skills/supernode-modeling/references/training-faults.md)、[训练可靠性与计时边界](../../skills/supernode-modeling/references/training-reliability.md)、[算子轨迹细化](../../skills/supernode-modeling/references/operator-traces.md)。
