# 十万卡与二十万卡分级训练推算

对大规模、规则、均衡的 FP8 MoE 训练，使用独立清单和普通 CLI。原生逐事件 `simulate` 仍用于小规模逐卡明细。需要真实数据集分桶、故障与恢复策略时选 [training-weak-study](training-weak-study.md)。

```powershell
python -m supernode_sim training-fidelity examples/training_fidelity.yaml --levels L0 -o outputs/levels/L0
```

省略 `--levels` 可执行全部支持的级别。查看 `report.md`、`cases.csv` 和 `result.json`。在结果的 `config` 中核对所有输入，在 `cases[].expansion` 中核对实际展开量。各级共用一份逻辑工作量与容量账本。

## 单步算子 Trace

```powershell
python -m supernode_sim training-fidelity examples/training_fidelity.yaml -o outputs/levels
```

1. 打开 `outputs/levels/operator_trace.html`，选择模型、卡数和级别。点时间条或算子行联动高亮，点“定位区间”查看短算子。切换“整步”“计算内部”“通信内部”时，分母依次为单步时长、全部计算服务时长、含重叠的全部通信服务时长。L0 使用独立资源分母。页面可以离线使用，下载当前场景或全部场景的 JSON。
2. 在 Chrome 地址栏输入 `chrome://tracing`，点 **Load** 选 `timeline.json` 或 `traces/` 目录下的单个 `.trace.json`。若浏览器提示内部调试页未启用，可按其提示查看 `chrome://chrome-urls`，或在 [Perfetto](https://ui.perfetto.dev/) 选择 **Open trace file**。导入前请区分普通 `result.json` 和包含 `traceEvents` 的时间线文件。
3. 汇总文件中每个进程代表一个独立的“模型 × 卡数 × 级别”组合，各自从 0 开始。每个场景只需导入一个文件。原算子轨道排在前面，时间构成和三条互斥轨道在同一进程内向下对齐。Trace Event 的 `ts` 和 `dur` 单位为微秒，`args` 中时长字段标注了各自的单位。极短的相邻切片有独立显示行，避免 Chrome 将其误判为嵌套调用。

| 视图 | 怎样解读 |
|---|---|
| 时间构成 · 100% | 仅计算、仅通信和 Overlap 按时间顺序互斥分段。三项均以单步时长为分母。只计算这条轨道就能还原整步。 |
| 仅计算、仅通信、Overlap | 三条轨道各自只显示属于该状态的区间。L1–L4 点击仅计算或仅通信可查到对应算子，Overlap 切片同时列出 `compute_operator`、`communication_operator`、`slice_pct_of_step` 和 `slice_pct_of_overlap`。配对取自等价阶段及 FSDP 比例拆分。L0 只有理想重叠，没有算子配对。零时长的状态不创建虚假切片。 |
| L0 资源下界 | 计算、HBM、SU 和 SO 各自从零堆叠。每条轨道上的百分比以本资源总需求为分母。最长轨道决定步时下界，并列按计算、HBM、SU、SO 顺序择一。其他资源上的算子仍有工作量。没有可推断的实际执行顺序。 |
| L1–L4 步时归因 | 在“步时归因”轨道按计算优先归因，通信只计未被计算掩盖的部分，合计 100%。FSDP 的稠密和专家 AllGather 按各自服务时间比例分摊暴露区间和预取区间。ReduceScatter 同样按服务时间分拆。 |
| 计算、通信 | 采用 `phase_graph` 聚合的代表卡全步时间，合并重复层。通信服务含预取和 CP/EP 重叠时间，斜纹表示被掩盖部分。禁止跨轨道累加或把 `operator_share_pct` 按事件重复求和。 |
| 子算子估算 | 稠密、共享和路由专家组按活跃参数拆分，QK 与 PV 按计算量等分，KV 与 dKV 按等载荷调用次数 3∶1 拆分，Dispatch 与 Combine 各半。细分在父区间内按权重排布，不能据此推断指令顺序、单核实测时延或跨层先后。 |

`operator_breakdown.svg` 总览每个场景的算子构成。`operator_breakdown.csv` 的 `granularity=group` 行可按场景汇总，`estimated_part` 行只能替换对应父项。用 `attributed_s / step_time_s × 100` 核对 `share_pct`，`service_s` 表示服务需求（L0 为单算子各资源需求最大值），`overlap_s` 在 L0 留空。程序读取 `result.json` 的 `cases[].operator_trace`。失败场景保留原因，不生成时间切片。合并图只依赖固定的算子和阶段类别，规模增加时不展开所有层、卡或报文。

原生 `simulate` 用户仍可导入该命令输出的 `timeline.json` 查看实际调度的仿真事件。需要大图的所有原始事件时用 `--full-detail`，不要把原生逐事件输出与上述分级估算混用。

### 计算、通信与重叠

打开交互视图的“Overlap 配对”，按交集时间排列同时执行的算子，选中一行可联动高亮并定位。计算和通信服务轨道都含重叠。查看单步占比时用下列口径。

在 L1–L4 原算子组切片中，`operator_exclusive_ms`、`operator_overlap_ms` 和 `overlap_partners` 显示整组的独占时间、重叠时间和对端。当前区间看 `slice_exclusive_ms`、`slice_overlap_ms`。同一段重叠会在双方各显示一次，整步只计算一次。算子表的 `exclusive_s` 和 `concurrent_s` 对应这两项服务时间，旧字段 `overlap_s` 仍只扣除被掩盖的通信。细分估算不推断独立的子算子配对。

```text
计算总时长 = 仅计算 + Overlap
通信总时长 = 仅通信 + Overlap
单步时长   = 仅计算 + 仅通信 + Overlap
```

L0 将本地服务取为计算与 HBM 两项下界的最大值，网络服务取为 SU 和 SO 下界的最大值，假定二者同时开始。较小值是理想重叠，不能推断实际调度。L1–L4 在每个算子起止点划分半开区间。首尾恰好相接的两段没有重叠。没有重叠时显示 0，不生成虚构的配对事件。

- `step_activity.svg` 和 `cases.csv` 的 `compute_only_pct`、`communication_only_pct`、`overlap_pct` 展示三项整步占比。对应的 `_s` 字段为秒。通信掩盖率另用 Overlap 除以总通信时长。
- `step_activity.csv` 与 `cases[].operator_trace.activity.intervals` 逐区间记录状态、起止和参与算子。`training.activity` 保留每个算子边界。`training.compute_only`、`training.communication_only`、`training.overlap` 按状态分行展示同一组区间。汇总时只选前者或后三者之一组。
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
- 固定候选数、硬件参数和采样预算时，每个点只计算一个代表卡和最多三个层模板。输入嵌入、末层输出及中间层按重数合并。完整 SU 与组的同域通信比例按周期和整数求和计算，不遍历卡、专家或层。对数级的几何计算与输入整数位宽有关。候选数、不同模型数和输出行数仍会影响主机成本。不能用此模式还原每个 rank 的事件、无规则拓扑或长尾。
- **L0** 取整步计算、HBM、SU 和 SO 的服务时间最大值。计算含重算和 Adam，MFU 分子只计有效前反向。忽略启动与依赖，用于筛除明显不可行的目标。输出是给定假设下的乐观估算。
- **L1** 复用弱扩展健康步的算子与通信公式。每卡有稠密及共享参数、因果 Attention、路由专家、Adam 四类工作。七类集合通信按组大小、步幅和域内比例计费，启动轮数为组大小以 2 为底的对数向上取整。分块重叠按 `overlap_efficiency` 折算，预取只能占用 CP/EP 尚未使用的计算窗口。梯度分片与外层归约完成后执行 Adam。检查 `phase_graph` 的等价阶段依赖和 `traffic_by_axis` 的暴露时间。各阶段合并了重复层，不代表某一层的物理时间线。

## L2 分块与分包

`--levels L0 L1 L2` 用相同工作量对照。可在清单顶层提供 `compute` 和 `network`，默认值在输出 `config` 中展开。示例参数均为假设。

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

## 检查主机开销

```powershell
python scripts/benchmark_training_fidelity.py examples/training_fidelity.yaml --repeats 7 -o outputs/levels/benchmark
```

在相同环境下比较固定模型翻倍卡数、固定卡数增加参数规模两个方向。先核对展开计数与容量状态，确认比较的是同一级别的完整计算，再读中位耗时、Python 新增分配峰值和比例。计时不含清单解析与报告导出。固定上限来自算法及采样预算，墙钟数据用于发现实现回退。

单个候选最多 3 个 GEMM 形状和 7 类集合通信 × 2 个域。每种形状最多 65536 次样本缓存行访问、2048 组向量微操作。每个域路径的包与 Flit 均先检查网络事件预算，再进入调度。每卡处理量、活跃卡数、参数总量、等效调用次数和逻辑网络总量均可增长，CPU 和内存主要由样本预算及种类数决定。固定预算不能同时提供任意规模的逐卡、逐包、逐指令完整轨迹。
