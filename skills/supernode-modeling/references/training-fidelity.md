# 十万卡与二十万卡分级训练推算

对大规模、规则、均衡的 FP8 MoE 训练，使用独立清单和普通 CLI。原生逐事件 `simulate` 仍用于小规模逐卡明细。需要真实数据集分桶、故障与恢复策略时选 [training-weak-study](training-weak-study.md)。

```powershell
python -m supernode_sim training-fidelity examples/training_fidelity.yaml --levels L0 -o outputs/levels/L0
```

省略 `--levels` 可执行全部支持的级别。查看 `report.md`、`cases.csv` 和 `result.json`。在结果的 `config` 中核对所有输入，在 `cases[].expansion` 中核对实际展开量。各级共用一份逻辑工作量与容量账本。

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

## 检查主机开销

```powershell
python scripts/benchmark_training_fidelity.py examples/training_fidelity.yaml --repeats 7 -o outputs/levels/benchmark
```

在相同环境下比较固定模型翻倍卡数、固定卡数增加参数规模两个方向。先核对展开计数与容量状态，确认比较的是同一级别的完整计算，再读中位耗时、Python 新增分配峰值和比例。计时不含清单解析与报告导出。固定上限来自算法及采样预算，墙钟数据用于发现实现回退。
