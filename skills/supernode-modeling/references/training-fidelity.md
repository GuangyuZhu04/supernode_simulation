# 十万卡与二十万卡分级训练推算

要区分专家计算、EP 传输和真正暴露的末块开销，可先做 [MegaMoE 单算子及整图对照](megamoe.md)。规则大规模解析模型的重叠假设与逐块 DAG 的实际调度结果要分开报告。

对规则 MoE 训练，使用独立清单和普通 CLI。需要真实数据集分桶、故障与恢复策略时选 [training-weak-study](training-weak-study.md)。原生 `simulate` 处理小规模自定义逐卡事件。

```powershell
python -m supernode_sim training-fidelity examples/training_fidelity.yaml --levels L0 -o outputs/levels/L0
```

省略 `--levels` 可执行全部支持的级别。查看 `report.md`、`cases.csv` 和 `result.json`。在结果的 `config` 中核对所有输入，在 `cases[].expansion` 中核对实际展开量。各级共用一份逻辑工作量与容量账本。

比较同一清单的多个级别时，建议一次运行 `--levels L1 L2 L3 L4`。同次调用可以复用输入相同的网络探针。逐层模式还会在同一模型和卡数下复用静态依赖图，各级仍单独求解事件时刻、等待和关键路径。L4 多卡回放只在本次窗口内复用完全相同的活动流带宽分配。切换清单或再次调用时会重新计算。

评估仿真器速度时，分别记录整批主机耗时与 `step_time_s` 所表示的预测训练步时。用 `python scripts/benchmark_training_fidelity.py --repeats 11` 检查单场景开销和输出摘要。该脚本逐点计时，跨级复用的收益需要对同一份清单计时整个 `run_training_fidelity` 调用。对比前后版本时保持级别、采样窗口、硬件假设和输出范围一致。

## 选择时序和服务模型

L1–L4 都由 MGraph 调度，局部探针只改变服务时间。需要解释慢卡、跨层预取、通信等待或单点扰动时，先加 `--mgraph` 跑无扰动整图，再用 [MGraph 配置与对照](mgraph.md#逐层跨卡预测)。只求均衡布局的快速估计时省略开关。L0 保持资源下界，不生成执行图。

| 时序 | 使用的依赖和结果 |
|---|---|
| `bounded`，默认 | 保留分块重叠预算和预取假设，调度 17 个等价阶段。看 `phase_graph`、`traffic_by_axis`、`mgraph_critical_path.csv`。不能推断某张卡的等待。 |
| `global`，加 `--mgraph` 或配置顶层 `mgraph` | 编译逐层操作、流序和跨卡通信组。按实际汇合和区间交集计算步时与暴露。看 `mgraph_events.csv`、`mgraph_rank_states.csv` 和 `mgraph_critical_path.csv`。 |

全局模式的算子轨道来自最晚结束卡，计算与通信主体都不活动的时间单列为 `idle_s`。用“仅计算 + 仅通信主体 + 重叠 + 空闲”核对步时。跨卡关键路径单独解释阻塞源。下文的等价阶段、三项分解和固定展开量均指默认压缩模式。

## Ascend 多机训练

下列三组运行使用同一份多机清单。依次检查基线、[v100 分析器参考参数](../../../examples/npu_sim/ascend-v100.yaml)、[同参数加合成 CA 样例](../../../examples/npu_sim/ascend-ca.synthetic.yaml)。三组均可在没有 CANN 的环境运行。替换为真实数据前，只报告假设下的变化。

~~~powershell
$study = 'examples/training_fidelity.yaml'
$chip = 'examples/npu_sim/ascend-v100.yaml'
$ca = 'examples/npu_sim/ascend-ca.synthetic.yaml'
python -m supernode_sim training-fidelity $study -o outputs/ascend-fidelity/baseline
python -m supernode_sim training-fidelity $study --ascend-profile $chip -o outputs/ascend-fidelity/model
python -m supernode_sim training-fidelity $study --ascend-profile $ca -o outputs/ascend-fidelity/ca
python scripts/benchmark_training_fidelity.py $study --ascend-profile $chip --repeats 3 -o outputs/ascend-fidelity/benchmark
~~~

也可在清单顶层写 `ascend: {profile: npusim_v100}`，与 `--ascend-profile` 二选一。外部文件内直接写 profile 及其参数。原清单 `compute` 显式字段优先，未给字段使用[参考参数](npusim-v100.md#将公开分析器参数映射到仿真)。不带 Ascend 配置时保留通用模型。板卡 HBM 容量、SU/SO 拓扑、通信带宽、效率和多 Die 布局仍由清单提供，不能从 NPUSim 的 OUT 或单核峰值推定。

| 级别 | 芯片参数怎样进入多机步时 | 检查位置 |
| --- | --- | --- |
| L0 | FP8 额定峰值取清单与参考整片上限的较小值，作为 MFU 分母。有效速率再受参与 AIC 数 × 时钟 × 单核 ops/cycle 和计算效率约束。Adam 另受 FP32 上限限制。HBM 带宽取清单与 OUT 约束的较小值后乘效率。保持四资源下界，不导入 CA 时间 | `ascend`、`resource_bounds_s`。SO 限速时计算下界变化可以不改变步时 |
| L1 | 以有效计算和 HBM 速率估算算子服务。可替换已匹配的本地 GEMM 工作份额，再算 CP、EP、FSDP 重叠、通信暴露和步时 | `operator_service_s`、`ascend.calibrated_families`、`overlap_s`、`mgraph.critical_path` |
| L2 | 对 FP8 输入和 FP32 累加检查 L1、L0A/B/C 容量。按满波、边界块和尾波调度 MTE2 → MTE1 → Cube → FixPipe。读写同时受单核路径与整片带宽限制 | `compute_probes.*.stage_diagnostics`、`required_buffer_bytes`、`pipeline_cycles` |
| L3 | 样本 L2 命中折算整片读流量。按 L0C → UB → SIMD/SIMT → UB → MTE3 写出，检查每个 AIV 的 UB 容量、端口和冲突。双 AIV 取较慢一侧 | `cache`、`vector.aivs`、`ub_required_bytes_per_aiv`、`bank_conflict_cycles`。输出通道标为 `MODELED_MTE3_OUT` |
| L4 | 加入矩阵流水的下发间隔、槽复用、向量寄存器依赖、在途限制、每波同步和末波核间拖尾。HBM 控制器、跨 Die、网络信用流控和能耗随实际调度计算 | `issue_wait_cycles`、`slot_wait_cycles`、`sync_cycles`、`tail_cycles`、`vector.outstanding_wait_cycles`。等待已进入调度，不再与步时相加 |

`ascend.vector.path` 选 `simd` 或 `simt`，`aiv_per_core` 选 1 或 2。普通 SIMD 用 `compute.ub_banks/ub_bank_bytes/ub_stride_bytes/ub_read_ports`。仅 SIMT 局部访问或 `access: gather / scatter / gather_scatter` 的对应方向采用 8 B 块与 32 组映射，索引步长可设 `indexed_stride_bytes`。冲突转换为端口轮次是估算。`matrix_issue_interval_cycles` 控制矩阵指令下发，`compute.issue_interval_cycles` 控制向量下发。`sync_cycles_per_wave` 是每波排空后的不可掩盖同步，`tail_fraction` 只延长最后一波一次。内置两项默认均为 0，示例的 40 周期和 12% 用于敏感性分析。不要把 DB 的跨度极差直接加到所有波上。

Ascend 模式每个 GEMM 至多生成五类波。每类回放至多 15 个完整 K 片和一个真实尾片，长 K 用预热后的六片一组外推。`expanded_k_slices` 统计实际递推，`pipeline_k_slices` 仅表示宽度类型上限。每波向量尾处理采用最大有效输出 tile 的代表值。流水等待和重叠为近似统计，不等同于完整指令轨迹。`ascend_pipelines.csv` 每行对应一个代表矩阵，区分流水估算与校准后整族时间。

### 将真实 CA 报告绑定到分级训练

1. 复制示例 profile 和[采集 manifest](../../../examples/npu_sim/fidelity.manifest.synthetic.json)。按[采集与数据库配对指南](npu-simulator.md)提供完整环境、真实 kernel 二进制哈希、tiling、布局、输入输出、正确性和全核证据。每条 `kernels` 记录指向一个模型、一个算子族和一个阶段。仅支持无 split-K 的本地 FP8 二输入、单输出 GEMM，不能把 BF16 报告、融合算子或多卡通信窗口套用到这里。
2. `family` 取 `dense_and_shared`、`causal_attention` 或 `routed_experts`。按实现填写 `calls_per_rank`，它是**一次训练步中每卡的实际匹配次数**，不能乘集群卡数。`phase` 的 `forward/recompute` 使用代表矩阵 (M,N,K)，`dgrad` 使用 (M,K,N)，`wgrad` 使用 (K,N,M)。每个阶段最多占该族 1/4 FLOPs，同一模型、族、阶段只接受一份覆盖声明。
3. 运行 `python -m supernode_sim training-fidelity $study --ascend-profile $ca --list-npusim-targets`。把对应数组项写入采集 manifest 的 `target`，不能套用原生事件的 target。配置 `capture.summary`、`capture.manifest` 和可选 `capture.kernel_db`，相对路径从声明它们的 profile 或清单目录解析。只绑定设备窗口，不能包含额外主机启动。不同卡数共享同一份本地证据的前提是本地形状、实现、并行切分和运行环境相同。
4. `policy: validate` 保持步时并报告偏差。`calibrate` 把该族校准前服务乘未覆盖比例，再加各已覆盖阶段的 `CA 窗口 × 每卡次数`，保留有效算力和整族 HBM 下界。覆盖按 `2MNK × 次数 / 该族每卡整步 FLOPs` 计算。外层通信仍独立调度。校准不修改逻辑 FLOPs、HBM 字节或网络载荷。使用不同的独立数据验证误差。
5. 在 `result.json` 查看 `npusim_captures` 的来源与时钟，`cases[].ascend.comparisons` 的证据类型、覆盖和相对偏差，以及 `calibrated_families` 的替换前后服务秒。L2–L4 对换轴的反向形状单独回放作比较，实际替换仍按原族服务占比分摊。流水均值和重叠率差值为模型减报告，样本数与 DB 核数不符时跳过对照。CSV 中 `ca_service_delta_s` 是通信重叠前的计算增量。核对 `step_activity.csv` 与 `step_time_s`，不能将该增量直接当成整步变化。

Python 路径使用 `load_fidelity_study(manifest, ascend_profile=...)` 预先核验文件，随后调用 `run_case`，或直接调用 `run_training_fidelity`。基准脚本的计时不含报告导入。变更模型、实现或硬件范围后重新载入。

## 单步算子 Trace

```powershell
python -m supernode_sim training-fidelity examples/training_fidelity.yaml -o outputs/levels
```

1. 打开 `outputs/levels/operator_trace.html`，选择模型、卡数和级别。点时间条或算子行联动高亮，点“定位区间”查看短算子。切换“整步”“计算内部”“通信内部”时，分母依次为单步时长、全部计算服务时长、含重叠的全部通信服务时长。L0 使用独立资源分母。页面可以离线使用，下载当前场景或全部场景的 JSON。
2. 在 Chrome 地址栏输入 `chrome://tracing`，点 **Load** 选 `timeline.json` 或 `traces/` 目录下的单个 `.trace.json`。若浏览器提示内部调试页未启用，可按其提示查看 `chrome://chrome-urls`，或在 [Perfetto](https://ui.perfetto.dev/) 选择 **Open trace file**。导入前请区分普通 `result.json` 和包含 `traceEvents` 的时间线文件。
3. 汇总文件中每个进程代表一个独立的“模型 × 卡数 × 级别”组合，各自从 0 开始。同一场景的线程是不同展示轨道。点击切片查看算子 ID、时长、占比、重叠及可用的采样参数。Trace Event 的 `ts` 和 `dur` 单位为微秒，`args` 中时长字段标注了各自的单位。极短的相邻切片有独立显示行，避免 Chrome 将其误判为嵌套调用。

| 视图 | 怎样解读 |
|---|---|
| 时间构成 · 100% | 仅计算、仅通信和 Overlap 按时间顺序互斥分段。三项均以单步时长为分母。只计算这条轨道就能还原整步。 |
| Overlap · 重叠配对 | L1–L4 从代表卡的计算与通信服务区间取交集。点击切片，查看 `compute_operator`、`communication_operator`、`slice_pct_of_step` 和 `slice_pct_of_overlap`。配对取自等价阶段及 FSDP 比例拆分。L0 只有理想重叠，没有算子配对。 |
| L0 资源下界 | 计算、HBM、SU 和 SO 各自从零堆叠。每条轨道上的百分比以本资源总需求为分母。最长轨道决定步时下界，并列按计算、HBM、SU、SO 顺序择一。其他资源上的算子仍有工作量。没有可推断的实际执行顺序。 |
| L1–L4 步时归因 | 在“步时归因”轨道按计算优先归因，通信只计未被计算掩盖的部分，合计 100%。FSDP 的稠密和专家 AllGather 按各自服务时间比例分摊暴露区间和预取区间。ReduceScatter 同样按服务时间分拆。 |
| 计算、通信 | 采用 `phase_graph` 聚合的代表卡全步时间，合并重复层。通信服务含预取和 CP/EP 重叠时间，斜纹表示被掩盖部分。禁止跨轨道累加或把 `operator_share_pct` 按事件重复求和。 |
| 子算子估算 | 稠密、共享和路由专家组按活跃参数拆分，QK 与 PV 按计算量等分，KV 与 dKV 按等载荷调用次数 3∶1 拆分，Dispatch 与 Combine 各半。细分在父区间内按权重排布，不能据此推断指令顺序、单核实测时延或跨层先后。 |

`operator_breakdown.svg` 总览每个场景的算子构成。`operator_breakdown.csv` 的 `granularity=group` 行可按场景汇总，`estimated_part` 行只能替换对应父项。用 `attributed_s / step_time_s × 100` 核对 `share_pct`，`service_s` 表示服务需求（L0 为单算子各资源需求最大值），`overlap_s` 在 L0 留空。程序读取 `result.json` 的 `cases[].operator_trace`。失败场景保留原因，不生成时间切片。合并图只依赖固定的算子和阶段类别，规模增加时不展开所有层、卡或报文。

原生 `simulate` 用户仍可导入该命令输出的 `timeline.json` 查看实际调度的仿真事件。需要大图的所有原始事件时用 `--full-detail`，不要把原生逐事件输出与上述分级估算混用。

### 计算、通信与重叠

打开交互视图的“Overlap 配对”，按交集时间排列同时执行的算子，选中一行可联动高亮并定位。计算和通信服务轨道都含重叠。查看单步占比时用下列口径。

```text
计算总时长 = 仅计算 + Overlap
通信总时长 = 仅通信 + Overlap
单步时长   = 仅计算 + 仅通信 + Overlap
```

L0 将本地服务取为计算与 HBM 两项下界的最大值，网络服务取为 SU 和 SO 下界的最大值，假定二者同时开始。较小值是理想重叠，不能推断实际调度。L1–L4 在每个算子起止点划分半开区间。首尾恰好相接的两段没有重叠。没有重叠时显示 0，不生成虚构的配对事件。

- `step_activity.svg` 和 `cases.csv` 的 `compute_only_pct`、`communication_only_pct`、`overlap_pct` 展示三项整步占比。对应的 `_s` 字段为秒。通信掩盖率另用 Overlap 除以总通信时长。
- `step_activity.csv` 与 `cases[].operator_trace.activity.intervals` 逐区间记录状态、起止和参与算子。Trace 中的 `training.activity` 合并相邻同状态区间，`training.overlap` 按配对保留明细。不能将两个轨道再次相加。
- 在 Perfetto 的 SQL 查询页可按进程核对三项时间。Perfetto 的 `dur` 单位为纳秒，下面转换为毫秒。

```sql
SELECT p.pid, p.name AS scenario, extract_arg(s.arg_set_id, 'args.state') AS state,
       round(sum(s.dur) / 1e6, 3) AS duration_ms
FROM slice s JOIN thread_track tt ON s.track_id = tt.id
JOIN thread t USING (utid) JOIN process p USING (upid)
WHERE s.category = 'training.activity'
GROUP BY p.pid, p.name, state ORDER BY p.pid, state;
```

## 适用范围

- [清单](../../../examples/training_fidelity.yaml) 保留弱扩展研究的模型假设，10T、20T 是标称量，按形状推得约 9.649T、19.844T。精确参训 100000、200000 卡，采用合成 SU1000、FSDP4000、EP32，外层 DP 为 25、50。换成其他 SU 时须同时核对卡数和 `su_rtt_us`。不自动取整。单卡 2048 token，完整序列 8192，CP4。固定每卡负载，卡数翻倍时全局 batch 也翻倍。
- 所有层的 MHA/GQA、MoE 结构相同。TP=PP=1、整层重算、BF16 激活和梯度、FP32 Adam，梯度累积为 1。所有设备均衡，路由均匀。优先检查 HBM 准入，失败时保留原因，不给步时。替换硬件假设和来源后，用独立实测检验。
- 默认压缩模式下，固定候选数、硬件参数和采样预算时，每个点只计算一个代表卡和最多三个层模板。输入嵌入、末层输出及中间层按重数合并。完整 SU 与组的同域通信比例按周期和整数求和计算，不遍历卡、专家或层。对数级的几何计算与输入整数位宽有关。候选数、不同模型数和输出行数仍会影响主机成本。不能用此模式还原每个 rank 的事件、无规则拓扑或长尾。
- **L0** 取整步计算、HBM、SU 和 SO 的服务时间最大值。计算含重算和 Adam，MFU 分子只计有效前反向。忽略启动与依赖，用于筛除明显不可行的目标。输出是给定假设下的乐观估算。
- **L1** 复用弱扩展健康步的算子与通信公式。每卡有稠密及共享参数、因果 Attention、路由专家、Adam 四类工作。七类集合通信按组大小、步幅和域内比例计费，启动轮数为组大小以 2 为底的对数向上取整。压缩模式的分块重叠按 `overlap_efficiency` 折算，预取只能占用 CP/EP 尚未使用的计算窗口。梯度分片与外层归约完成后执行 Adam。检查 `phase_graph` 的等价阶段依赖和 `traffic_by_axis` 的暴露时间。各阶段合并了重复层，不代表某一层的物理时间线。

## L2 分块与分包

`--levels L0 L1 L2` 用相同工作量对照。可在清单顶层提供 `compute` 和 `network`，默认值在输出 `config` 中展开。示例参数均为假设。

以下为未指定 `ascend` 时的通用估算。单核速率按 `整片有效 FLOP/s ÷ clock_hz ÷ active_cores` 反推。减少参与 AIC 数而固定整片速率会抬高单核速率。Ascend 模式另受上述单核和整片约束，不把 `ai_core_active` 直接当作 AIC 数。

```yaml
compute: {tile_m: 128, tile_n: 128, tile_k: 64, input_buffers: 2, active_cores: 32}
network: {payload_bytes: 4096, header_bytes: 64, su_hops: 2, so_hops: 4, sample_packets: 128}
```

- 稠密/共享、因果注意力、路由专家分别取本地投影、QK 面板、平均分派向上取整的专家 GEMM 作为速率样本。FP8 分块、FP32 累加。每个形状只回放一个忙核和至多两个 K 片，用稳态间隔、输出波数和补齐量推算整矩阵。按算子族 FLOPs 换算等效调用数，保留原有 HBM 流量下界。Adam 保留独立 FP32 模型。检查 `compute_probes`，不要把等效调用数解释为实际 kernel 数。
- 将每类集合通信按逻辑轮次分摊为 SU、SO 两种平均消息，逐跳存储转发。每条路径最多采样 `sample_packets` 包（含真实尾包）。首包填充和整步重复轮次通过算术计算，路径启动只计一次。各域按有效带宽串行计费，使用已扣除协议损耗的带宽时避免重复计头。检查 `network_probes` 及每卡 `projected_packets` 和 `projected_wire_bytes`。不存在跨消息逐包时间线或全网队列重放。
- 用 [完整 GEMM 小图](tile-pipeline.md) 和 [逐包小图](packet-simulation.md) 核对局部机制。多形状与长尾、异构节点、跨算子缓存状态和通信抢占 HBM 的精度需要实测验证。机时与逐包数据量分开报告。

专家样本 M 取整组分派到单个本地专家的每块平均行数向上取整。分母为本卡专家数乘实际块数，分子为每卡 token 乘 top-k。EP 和分块会改变填充开销，但不改变有效 FLOPs。

## L3 局部访存和拥塞反馈

- 计算端对 FP8 输入面板按缓存行生成地址。用 `l2_sets`、`l2_ways` 和 `line_bytes` 设置冷启动组相联 LRU，按 A/B 各自的未命中率推算读流量，并保留首次读取下界。C 写穿。每种形状最多回放 `sample_tiles × sample_k_slices` 个输出与 K 片组合，单个计算样本检查 65536 行访问上限。向量尾处理采用加载、重定标和写回的寄存器依赖模型。对照 `ub_stride_bytes` 为 32 和 512，检查 `sample_metrics.bank_conflict_cycles`、算子服务与步时变化。参数描述假想实现，不代表真实芯片地址映射。
- 网络端将同一份消息分配给至多 `max_incast` 个同时发送的入口，代表一个共享优先级和一个有限 FIFO。占用达到 `xoff_bytes` 后触发延迟暂停，降到 `xon_bytes` 后恢复。达到 `ecn_bytes` 时打标，发送方按 `feedback_s` 后的通知乘性降速，未标记反馈时加性恢复。可以独立关闭 `pfc_enabled`、`ecn_enabled`。超出 `buffer_bytes` 的在途包采用理想上游暂存，记录 `upstream_holds`。队列等待含暂存时间，交换机峰值不含暂存字节。未模拟丢包重传、多优先级或完整 DCQCN。
- 仅将超出理想发送与流水填充的样本时间按字节外推。报告中 `sample_metrics` 是实际窗口的合并观测，不能将暂停次数当作全网统计。默认每路径 32 包，示例选 128 包。对结果敏感的场景比较 128、256、512 包，检查反馈是否来得及改变后续发送、局部速率是否收敛。每路径独立检查 `max_sample_events`，超限明确报错。

## L4 指令、访存与信用流控

- 在 L3 之上模拟向量尾处理的加载、转换和写回微操作，跟踪寄存器就绪、复用、发射间隔和在途上限。`vector_latency_cycles` 是结果依赖延迟，`vector_ii_cycles` 约束连续启动间隔，`max_outstanding` 约束已发射未完成指令，`register_bytes` 约束展开度。比较 `vector.outstanding_wait_cycles` 和整步时延。这里回放合成微操作，未执行芯片二进制或模拟自动 spill。
- 读取未命中时按缓存行轮转 HBM 通道，按行映射到 Bank。统计开行与行命中，取最忙 Bank、通道总线和跨 Die 读服务的最大用时。片上互联由 `noc_Bps` 约束。多 Die 需要 `dies` 均分核和通道，提供 `inter_die_Bps`，输出 tile 与通道均采用轮转放置。真实地址交织、缓存共享域与仲裁策略需验证。
- 缓存面板按 K 维分层取样，避免短前缀始终落在少数 Bank。示例 `sample_k_slices=16`。可加倍到 32 比较 `controller.sampled_banks`、命中率、读带宽和步时。若结果随窗口明显变化，报告区间和不稳定原因。不要将两次相近的步时解释为硬件精度。
- `network.l4_credit_domains` 指定信用流控域，示例仅启用 SU，SO 保留 L3 的缓存及反馈策略。包尾补齐到整 Flit。窗口为 `min(credit_flits, floor(buffer_bytes/flit_bytes))`，从注入到交换机发完并经过 `credit_return_s` 前占一个信用。长消息再核对信用窗口的吞吐上限。对比级别时标出协议变化。可设空列表以固定 L3 的网络模型，单独比较芯片侧细化。
- 可选 `energy` 要求来源和明确系数。L4 按补齐执行量、Adam、算子 HBM、板级静态功耗、互联逐跳字节分别计费，按卡数推算集群能耗。可选 `thermal` 按单节点热阻热容和步平均功耗解析计算步末与稳态温度。外部互联不计入计算板温度。未模拟散热设施、自动降频和功耗对步时的反馈。

## 多流通信与带宽竞争

命令行回放、合成样例、单卡实测配对与留出评分见[训练 Trace 对照与校准](training-fit.md)。以下是直接构造依赖图的 Python 接口。

需要对照多条 HCCL 流、异步预取与梯度归约时，可在分级探针后使用 Python 接口 [fidelity_contention.replay](../../../supernode_sim/fidelity_contention.py)。`training-fidelity --mgraph` 的每卡通信流串行，无法表示多条 HCCL 流争用同一端口。L0 仍用资源下界。L1–L4 需要从实际模型或调度 trace 构造代表卡依赖图。以下示例的 RS 先发，AG 晚 1 ms 开始传输，二者共享同一个方向的 100 GB/s。

```python
from supernode_sim.fidelity_contention import replay

events = [
    dict(id=1, stream="s45", deps=[], startup_s=0,
         legs=[dict(duration_s=.004, work={"uplink": 400e6})]),
    dict(id=2, stream="s47", deps=[], startup_s=.001,
         legs=[dict(duration_s=.001, work={"uplink": 100e6})]),
]
intervals = []
rs, ag = replay(events, {"uplink": 100e9}, on_interval=lambda *x: intervals.append(x))
assert abs(rs["end_s"] - .005) < 1e-12 and abs(ag["end_s"] - .003) < 1e-12
```

1. 同一条流同时只能执行一个操作。已就绪的同流操作按整数 id 从小到大选择。需要程序顺序时显式写入 `deps`。一个操作可有多条同时启动的路径，独立完成，最后一条完成后才释放流并满足后继。零路径且启动时长为正表示纯等待。
2. 每条路径的 `work` 以资源名映射到工作量，容量以相同单位每秒给出。私有下界 `duration_s` 与共享工作量同时生效。用包或 Flit 探针时，将已经计入的固定启动从传输服务中扣除。可按传输独占秒数建共享通道，容量为 1，另按字节计共享端点和 HBM。计算与通信的 HBM 需求须引用同一个资源名。不要把已测并发跨度全当作独占链路时长。
3. `ready_s` 到 `start_s` 是同流排队，至 `active_s` 是独占流但未传输的启动阶段。各路径只在其后申请资源，竞争增时用 `end_s - start_s - solo_s`。回调参数是区间起止秒和各路径每秒工作进度，键为 `(id, 路径下标)`。进度乘该路径负载即分配速率。逐区间核对总速率不超过容量、每条路径进度积分为 1。
4. 设备操作窗口重叠、同路径实际传输重叠、共享资源饱和分别报告。跨两个域的同一操作只计一次并发。融合 EP 若无法单独观测，在与原始记录比较时按整核合并。按独立运行对照单路、双路及以上时长、关键配对、暴露通信、端点字节和设备活动时长。注明拟合所用数据、未建模等待和计时口径，不能累加各流增时来估计单步损失。

## 检查主机开销

```powershell
python scripts/benchmark_training_fidelity.py examples/training_fidelity.yaml --repeats 7 -o outputs/levels/benchmark
```

在相同环境下比较固定模型翻倍卡数、固定卡数增加参数规模两个方向。先核对展开计数与容量状态，确认比较的是同一级别的完整计算，再读中位耗时、Python 新增分配峰值和比例。计时不含清单解析与报告导出。固定上限来自算法及采样预算，墙钟数据用于发现实现回退。

在默认压缩模式且未启用逐算子配置时，单个候选最多 3 个 GEMM 形状和 7 类集合通信 × 2 个域。每种形状最多 65536 次样本缓存行访问、2048 组向量微操作。每个域路径的包与 Flit 均先检查网络事件预算，再进入调度。每卡处理量、活跃卡数、参数总量、等效调用次数和逻辑网络总量均可增长，CPU 和内存主要由样本预算及种类数决定。固定预算不能同时提供任意规模的逐卡、逐包、逐指令完整轨迹。

<!-- provenance: supernode-modeling/v1/5ffaddf71f0a51639fa134b4d0b4a372 -->
