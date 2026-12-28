# MGraph 全局时序与训练窗口回放

先确定依赖，再绑定各节点的服务时间。分级预测用算子与通信模型提供服务，带时长回放从同一时钟的事件提取服务和启动间隙。两者共用[流序、集合通信汇合和关键路径算法](../../../supernode_sim/mgraph.py)，参考 [MGraph v2](https://arxiv.org/abs/2612.11421v2) 第 3.1、3.4 节和附录 D。程序不采集运行时数据。

## 先选证据

| 输入与问题 | 建议入口 | 可报告的范围 |
|---|---|---|
| 已知规则 MoE 布局，要比较预取、慢卡、跨组等待或不同硬件 | `training-fidelity` 加 `--mgraph` | 逐层跨卡预测。只做均衡初筛可省略开关 |
| 已有异构算子、微批、分桶与多条 HCCL 流的结构 | [多流与跨卡训练预测](training-operators.md#多流与跨卡训练预测) | `--schedule` 声明流序、信号与同步组。`--ports` 调度各代表卡端口和 HBM。没有同伴工作量时保留单卡对照 |
| 有同步时钟、依赖及完整通信组，想改算子耗时或调度 | `--trace` | 同任务的局部变化。需要独立候选实测才能评价预测误差 |
| 有代表卡训练图的 L1–L4 结果 | `--dag-events` 和 `--rank` | 固定已模拟的流内执行顺序，通信窗口无法拆出其他卡的等待 |
| 已有 [L4 窗口](l4-replay.md)，要核实算力优化 | `--l4-operations`、`--l4-spec` 和 `--l4-study` | 同时给出操作级回放和分包、端口与 HBM 重新竞争后的窗口时长 |

## 异构图的调度与校验

当每层的并行组、算子、主机控制路径不同，或者需要核对真实共享上联时，使用[训练 DAG 联合调度](training-execution.md)。`signals.after_part` 会在生产者内部生成通知点，保留后续阶段与整算子消费边。跨卡传输可显式逐轮汇合，关键路径沿每轮最后完成的发送者回溯。按 `mgraph_max_error_s` 检查模拟时钟复算，按 `rendezvous.csv` 与 `group_coverage.csv` 核查同步覆盖。没有组内差异信息时等待栏留空。独立拟合与真实时延评分需另做。

## 逐层跨卡预测

从仓库根目录运行。用同一份[8 卡两层训练清单](../../../examples/training_fidelity_operators.yaml)，第二次运行仅在 rank 4 的一次专家调用前增加 28 µs 相对启动间隙。可直接指定 L4，无需预先跑低级别。

```powershell
$study = "examples/training_fidelity_operators.yaml"
python -m supernode_sim training-fidelity $study --mgraph --levels L1 L2 L3 L4 -o outputs/mgraph-base
python -m supernode_sim training-fidelity $study --mgraph examples/mgraph_training.yaml --levels L1 L2 L3 L4 -o outputs/mgraph-slow
```

合成示例的 L1 步时从 301.2912 增至 327.3387 µs。rank 5 在 `forward.0.combine.3@5` 等待约 26.0475 µs。检查 rank 4 的 `forward.0.routed_experts.3@4` 和同一时段的通信流，可以看到 28 µs 中约 1.9525 µs 被已有通信覆盖。随后 rank 0、1、2、3、6、7 在 `recompute.1.fsdp_ag_dense` 等待同一延迟。用 `trace_ranks: [0, 1, 2, 3, 4, 5, 6, 7]` 可逐卡核对。L4 对应步时增加 26.0353 µs。这个例子验证延迟传播，无法说明真机误差。

### 设定实验

均衡图的 `compute_to_comm_cycles`、`comm_to_compute_cycles` 为跨流通知的单向周期数，按计算时钟换算，缺省为 0。对每个显式跨流前驱分别取“前驱结束＋通知延迟”，再与接收流就绪、间隙和绝对释放取最大值。接收流忙时可以覆盖通知。Python 的 `Operation.notify` 使用调用者选定的时间单位。若通信可随生产者启动、等待部分桶或涉及多条 HCCL 流，使用异构图的 `signals` 和有向端口。

规则模式的 `mgraph_windows.csv` 和 `mgraph.finish_windows` 按最晚结束卡提供含汇合等待的通信窗口。原来的 `comm_exposed_s` 只计通信主体。全窗口暴露等于主体暴露加 `exposed_rendezvous_s`，这段时间已从窗口口径的 `idle_s` 中扣除。计算覆盖的等待另见 `covered_rendezvous_s`，不能再加到整步。

[配置文件](../../../examples/mgraph_training.yaml)也可写在清单顶层的 `mgraph` 下，二选一。Python 入口为 `run_training_fidelity(study, ['L1', 'L4'], mgraph=profile)`，`profile` 可用路径或字典。空字典执行无扰动全局基线。

- `adjustments` 中每项按 `op` 和可选的 `ranks`、`layer`、`phase`、`chunk` 选择调用。卡号、层号和块号从 0 开始。省略的维度全选，多个条件取交集。阶段为 `forward`、`recompute`、`backward`、`optimizer`。选择器需在每个可行场景命中，改同一调用的参数放在一项中。
- 计算用 `dense_and_shared`、`causal_attention`、`routed_experts`、`adam`。通信可用 `comm_by_collective` 中的族名，也可单选 `cp_kv`、`cp_dkv`、`dispatch`、`combine`。例如 `{op: combine, phase: backward, service_scale: 0.8}` 缩短全部反向 Combine 主体 20%，保留到达等待的动态变化。
- `gap_us` 是每次依赖满足后的相对延迟，`release_us` 是相对步起点的绝对释放下界。开始时刻取“最后一个前驱结束 + 间隙”与释放下界的最大值。同一 rank 同一流自动串行。每次同步调用的主体从本组最晚启动时刻开始，各卡保留自己的主体长度。延迟、倍率均为情景假设，改变字节、拓扑或硬件时重新运行相应后端。
- `trace_ranks` 选要导出的物理卡，程序总会包含一张最晚结束卡。查看 `mgraph_events.csv` 的 `deps`、`ready_s`、`start_s`、`service_start_s`、`wait_s`、`service_s`、`end_s`。事件与 CSV 用秒，参数中的间隙和释放用微秒。导出卡数不改变调度。

### 检查时序和规模

1. 看 `cases[].mgraph`。L1–L4 复用同一套前向、逐层重算与反向、梯度同步、Adam 依赖。每卡一条计算流和一条通信流，CP 按 tile 传 KV 和 dKV，EP 提前一块 Dispatch，FSDP 依 `prefetch_layers` 预取。服务预算来自该级的算子、分包或微架构模型。按调用数拆分通信，各层同族服务均摊。有阶段明细时按主算子时长权重拆分计算，否则按前向、重算、反向 1∶1∶2 分摊。此模式从实际区间取重叠，忽略 `overlap_efficiency`。
2. 核对 `mgraph_critical_path.csv`。沿 `arrival_id` 到最后到达者，再沿 `blocker_id` 回溯。并列只选一条。`critical_compute_s + critical_comm_s + critical_delay_s = step_time_s`。最晚结束卡的活动分解另用 `compute_service_s + comm_exposed_s + idle_s`。主体可与计算重叠，逐卡等待不重复相加。最晚结束卡不一定是阻塞源。
3. 有扰动时，`comparison` 保留同级、同配置、同反馈条件下的无扰动步时和 MFU。`delta_s` 为当前减基线，正值表示变慢。`edited_service_delta_s` 是所有命中卡上服务变化的总和，不含间隙。另看 `mfu_delta`、`baseline_critical_comm_s` 及两次关键路径的变化。合用 `--l4-replay` 时，`l4_reference` 是保留扰动、尚未替换通信主体的另一组对照。[局部反馈与提前发包](l4-replay.md#将通信主体回填到整步) 回填先调整该族的模型服务预算，再按调用数分摊并应用逐卡扰动。窗口内 `family + fraction` 读取未施加全局扰动的模型服务，窗口内的偏差需在窗口清单中声明。
4. `mgraph_rank_states.csv` 给出每类状态的代表 rank、卡数和等待。`raw_comm_s = rendezvous_wait_s + body_s`。相同扰动且在每种通信组中看到相同对端状态集合的卡能复用时钟。每类 `multiplicity` 加总应等于参训卡数。小图把 `reuse_rank_states` 设为 `false` 可逐卡核对。大图比较 `logical_nodes` 与 `materialized_nodes`，不要把逻辑节点数当成驻留内存。非均衡分组需扫描卡号，默认 `max_partition_ranks` 为 100 万。默认 `max_events` 为 25 万，限制实际调度节点和按需跟踪规模，超限报错。
5. 全局模式继承规则训练清单的 TP=PP=1、整层重算和均衡工作量假设。它能推演指定 rank 的服务偏差和启动抖动，未自动重建真实 token 分布或多流 HCCL 争用。同步模型不能推断提前接收或逐包队列。评估异步收发时用 [L4 窗口](l4-replay.md)，评估同卡多流抢带宽时用[有向端口模型](training-operators.md#有向端口与通信重叠)。

## 可复跑的合成双卡示例

从仓库根目录执行。省略 `--edits` 时只做基线核对和关键路径分析。

```powershell
$tool = "skills/supernode-modeling/scripts/run_mgraph.py"
python $tool --trace examples/mgraph_window.yaml --edits examples/mgraph_edits.yaml -o outputs/mgraph-demo
```

[原始图](../../../examples/mgraph_window.yaml) 中 rank 0 和 1 在第 21 和 13 µs 进入 Combine。汇合后两卡各执行 5 µs，再各算 4 µs。下表是[两个独立修改](../../../examples/mgraph_edits.yaml)的结果。

| 情形 | 最后到达的 rank | rank 0 等待 | rank 1 等待 | 窗口结束 |
|---|---|---:|---:|---:|
| 原始图 | 0 | 0 µs | 8 µs | 30 µs |
| rank 1 专家耗时减半 | 0 | 0 µs | 14 µs | 30 µs |
| rank 0 专家耗时减半 | 1 | 2 µs | 0 µs | 22 µs |

先优化最后到达者，再看新瓶颈。这里 rank 0 节省的 10 µs 中，2 µs 被对端等待吸收。若把 rank 1 原有的 13 µs Combine 总时长固定下来，就会误判优化无收益。

## 对接现有仿真结果

以下命令续用 `$tool`。第一组把同一份 [L4 清单](../../../examples/l4_replay_operators.yaml) 交给两个模型。第二组只读代表卡事件。仿真导入的 `source.status` 始终为 `assumed`。

```powershell
$study = "examples/training_fidelity_operators.yaml"
$spec = "examples/l4_replay_operators.yaml"
python -m supernode_sim training-fidelity $study --levels L4 --l4-replay $spec -o outputs/mgraph-source
python $tool --l4-operations outputs/mgraph-source/l4_replay/operations.csv --l4-spec $spec --l4-study $study --edits examples/mgraph_l4_edits.yaml -o outputs/mgraph-l4

python skills/supernode-modeling/scripts/run_training_dag.py examples/training_dag_study.yaml --graph examples/training_dag_synthetic.yaml --levels L4 -o outputs/mgraph-dag-source
python $tool --dag-events outputs/mgraph-dag-source/L4/events.csv --rank 0 -o outputs/mgraph-dag
```

L4 操作 ID 采用 `操作名@rank`，按原清单的流序和 `after` 补边，非零 `ready_us` 是绝对释放下界。DAG 使用桶级事件 ID 的字符串形式，如 `"3"`，保留显式依赖和实际入流顺序，融合 EP 按计算统计。两种 CSV 的时间都从秒换算成微秒。

加 `--l4-study` 时要求原始清单能复现每个窗口的开始和完成时间，且候选只含正数计算时长倍率。操作级回放缩放整个计算窗口。L4 复核只缩放本地独占计算服务时间，保持 HBM 字节、网络载荷、链路与就绪约束，重新调度。查看 `l4_check` 中的 `max_queue_us` 和 `compute_changes[].hbm_floor_us`。示例中专家服务时间由 1.1 缩至 0.88 µs 后，访存下界仍为 1.1 µs，L4 窗口没有缩短。两模型有分歧时，针对资源变更采用重新调度的结果，保留差值和原因。这里比较的是 36.0096 µs 的局部窗口，原清单的 `step_feedback` 另有整步口径。

## 自有训练图与候选文件

- `--trace` 读 YAML 或 JSON。给出 `source`、`nodes` 和可选的 `collectives`。所有时间均为同一时钟、同一窗口零点的微秒数。用真实的提交顺序列出每条流的操作，记录跨流 Event、上下游数据、跨卡传输依赖。先校正各卡时钟偏移与漂移，不要各自减掉本卡首事件时间。
- 每个节点填写全局唯一的字符串 `id`、`rank`、`stream`、`op`、`kind`、`start_us`、`end_us`。类型用 `compute`、`communication` 或 `wait`。`deps` 是显式前驱 ID，同 rank 同 stream 自动追加前一条边。片段内不要同时计入父算子及其内核。单卡或异步通信保留未拆分的 `communication`。
- 同步集合在 `collectives` 中按每次调用声明完整 rank 列表，成员节点用 `collective` 引用该调用。多微批和不同桶要用不同调用名。每个成员必须恰好出现一次。若有成员结束早于最后一张卡到达，先检查时钟，再用多卡分包模型核实提前传输。程序拒绝将这种窗口当成同步组。
- 普通节点保留原始 `max(0, start − 最晚前驱结束)`。无前驱时锚定原始开始时刻。已知实际释放条件可写 `release: {offset_us: 28}` 或 `release: {signal: host_submit, offset_us: 2}`，取依赖就绪与绝对时刻或信号结束加偏移的较晚值，不再叠加原始间隙。间隙也可能来自未建模同步，不能单凭它判定 CPU 故障。
- `--edits` 的 `candidates` 下每个名字对应一组修改，保留名为 `baseline`。每组都从同一个基线出发。按 `ids` 精确选择，或按 `op` 和可选 `ranks` 选择所有匹配调用。同一节点的改动合并到一项中。先核对 `edited_nodes`，避免误改其他层或微批。
- `duration_scale: 0.8` 表示执行时长减少 20%，同步通信只缩短汇合后的主体。算力提升 20% 且完全计算受限时应使用约 0.8333。`duration_scale: mean` 将同名、每卡一次的可比计算替换为组均值，只用于负载与耗时近似线性的均衡假设。核实层、微批、阶段、精度和实现一致。
- `gap_scale` 缩放非根节点的原始间隙，不适用于显式释放。单个 ID 可用 `deps` 替换显式前驱，保留流内边和原始间隙。删除最后一个前驱会使该节点成为锚定的根节点。改边需有框架调度依据，成环会报错。

## 核对结果

1. 用 `report.md` 对照各方案，再看 `summary.json` 中的 `baseline.error_us`、`max_timestamp_error_us` 和 `clipped_gaps`。按论文的 0.1% 原窗长门限检查未修改结束时间，本实现还检查逐节点时间戳。原样复现只证明输入与回放自洽。候选 `reduction_pct` 为（基线结束 − 候选结束）/ 基线结束 × 100%。局部窗口的 `step_us` 只代表该窗口。
2. `replay_events.csv` 给出就绪、开始、最后到达、等待、主体起点与完成时刻。逐次调用按最后到达时刻重新汇合，每卡保留各自的主体长度。按参与者累计有 `raw_comm_us = rendezvous_wait_us + body_us + unsplit_comm_us`。未拆分部分的等待未知。逐卡 `activity_by_rank` 先取区间并集，`exposed_body_us` 剔除计算覆盖，`exposed_comm_us` 还包括未拆分通信的暴露部分。
3. `critical_path.csv` 给出每个方案的一条决定结束时刻的路径。遇到汇合，沿 `arrival_id` 跳到最后到达者，再按 `blocker_id` 回溯。并列时只列一条。路径上 `delay_us + service_us` 之和等于窗口结束时间，早到者的等待不再加一次。用 Perfetto 打开 `timeline.trace.json` 对比各卡的间隙、等待与主体。
4. 最晚到达不代表链路最慢。L4 的 `pre_rendezvous_messages` 统计全组到齐前已经开始发送的消息。只要大于零，`rendezvous_wait_us` 就可能包含实际传输。用原窗口 `messages.csv` 核对 `first_tx_s`。异步全交换尤其需要独立复核。固定间隙和通信主体无法预测新增主机饱和或端口争用。只有单卡时不推测其他卡的到达时刻。不要把窗口时间回填到无时长预测图，也不要把跨卡累计时长或局部优化量相加当成整步收益。

<!-- provenance: supernode-modeling/v1/49876afa2dd054f2b4b9d2c626f330c0 -->
