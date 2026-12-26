# 昇腾 MoE 训练弱扩展研究

**核心问题是 10T 模型在 950DT 十万卡上的长期有效训练性能。** 二十万卡是 2027 年建设假设下的扩展点。2T 用于与实测建立基线，20T 用于检查设计余量，这两项业务定位待产品线确认。50T、100T 只做趋势外推。

## 绑定负载并复跑

从仓库根目录运行。第一条命令可以在数据集选定前生成研究计划。第二条采用用户问题中的合成算例，正式分析时将 `--dataset` 换为实际训练数据的长度与装箱统计。

```powershell
python -m supernode_sim training-weak-study examples/training_weak_scaling_10t.yaml -o outputs/weak-study/plan
python -m supernode_sim training-weak-study examples/training_weak_scaling_10t.yaml --dataset examples/training_weak_scaling_dataset_example.yaml -o outputs/weak-study/example
python outputs/weak-study/example/reproduce.py
```

数据输入为 YAML/JSON，填写 `name`、`source` 和 `buckets`。每桶用 `name`、`sequence_length`、可选的出现次数 `count` 描述一种物理行。定长样本直接写完整长度。带填充的行可写 `{name: padded8k, sequence_length: 8192, document_lengths: [6500]}`。保留文档边界的装箱可写 `{name: packed8k, sequence_length: 8192, batching: packed, document_lengths: [4096, 3072, 1024]}`。这些数值仅为格式示例。使用用户给出的数据配置、分桶日志或 tokenizer 统计并记录来源。样本分布未知时保留待绑定状态。

令 `S` 为完整序列或装箱物理长度，`L` 为 CP 后本地长度，`N` 为实际参训卡数。默认每卡处理一份本地序列，梯度累积为 1，Attention 各卡持有不同的 token。

| 量 | 来源或计算 |
|---|---|
| 固定量 | 数据集和分桶、L = 2048 或 4096 |
| CP、全局批量、占用槽位 | CP = S / L，GBS = N / CP，每步槽位 = GBS × S = N × L。两次除法都要求整除 |
| 有效与计算 token | 有效 token = GBS × 每行有效文档长度之和。padded 按完整 S 计执行工作，packed 按段内因果对计注意力工作。GBS 计物理行，原始文档数另列 |
| 寻优 | EP、内层 FSDP、外层 DP 的可行组合、拓扑映射、预取和通算掩盖策略。外层 DP 由实际卡数和内层域决定 |

当 S = 8192 时，L = 2048 / 4096 分别得到 CP = 4 / 2。在**实际可用**的 1 万、10 万、20 万卡上，两档 GBS 依次是 2500 / 5000、25000 / 50000、50000 / 100000。若拓扑要求改用 98,304 张参训卡，须按 98,304 重新推导。EP 路由副本与 FSDP 参数副本不贡献新样本。对混合分布，报告的 `dataset_totals` 按各桶的物理行数折算步数、有效 token、健康与有效墙钟，再求总体吞吐。该值用于重复采样的稳态分布，有限数据的尾批由实际丢弃或补齐策略决定。以 `max_documents_per_step` 填写训练方给出的收敛上限，报告标记越界或上限未知。

## 五组对照

容量、带宽和 FLOP/s 使用十进制，序列与域的 K 使用 1024。Scale-out 800G/1600G 分别是单向 100/200 GB/s。保留各 SU 的 RTT 与单向链路启动时延转换。2T/10T/20T 的每 token 激活目标分别为 47B/153B/220B。按形状核对总量、激活量与差值后，用 `6 × 激活参数 × 有效 token + 12 × Hidden × 层数 × 文档内因果位置对数` 计算每步有效模型 FLOPs。执行 FLOPs 另计填充和一次前向重算。词表、注意力类型、KV 宽度等缺项应附来源和敏感性。当前采用全因果 MHA 代理。[硬件与模型配置](../../../examples/training_weak_scaling_10t.yaml)

| Case | 控制量与对照 |
|---|---|
| 1 集群扩展 | 10T、950DT、SU1024，1 万/10 万/20 万卡。按 2K、4K、8K 物理 FSDP 域分别保留获选候选及外层 DP，再比较全局获选值 |
| 2 超节点 | 10T、10 万卡、950DT，比较 SU128、512、1024。需要假设性 256、4096、12288 时在 `hypothetical_950_su_rtt_us` 显式给 RTT，报告标记为扩展假设 |
| 3 联合矩阵 | 2T/10T/20T × 1 万/10 万/20 万 × 本地 2K/4K，每个数据桶共 18 点。核心与可靠性重点组合共用相同健康结果 |
| 4 硬件与带宽 | 固定 10T、10 万卡、SU1024，对比 950DT/960DT/970DT。970DT 做 SU 400/800/1600 GB/s × SO 100/200 GB/s、HBM 容量和带宽分别减半、相同减容量下 DDR 承载 Adam 与主权重、算力翻倍、85% HBM 准入和掩盖敏感性。另按等标称总峰值变更卡数，核对实际总峰值以及归一化有效 FLOP/s。A6/A7 可代入业务提供的算力带宽比并保留命名与来源 |
| 5 可靠性 | 950DT 的 2T-万卡、10T-十万卡、10T-二十万卡、20T-二十万卡。扫描 MTTR 30/60/180/300/600/1800 秒，比较主备比例、进程/设备根因、网络降速、整 SU 故障、MTBF、检查点、全局回退和本地恢复。固定种子和装机故障域比对各策略 |

## 并行组、准入与数值边界

- 每个物理 HSDP 岛宽 F。Attention 的 CP 组和 EP 组覆盖同一批卡。岛内 dense 参数分 F 份，routed expert 仅在拥有相同专家的 F/EP 张卡间分片。岛内 AllGather/ReduceScatter 与岛间同分片梯度 AllReduce 独立计费。TP = PP = 1。对照紧凑 EP 与交错 EP 排卡。需要不规则组时，用现有原生 `execution.fsdp_domain` 与实际 rank 映射复核。[并行组配置](configuration.md#attention-和专家并行组)
- 目标卡数按 SU、CP 和 FSDP 的可行倍数取最近值，等距取较小值。采购上限为硬约束时设 `rounding: at_most`。先满足与目标的最小距离，再最大化该规模的 Effective MFU。记录装机和参与卡数、预留与尾部空闲、目标偏差及实际利用率。物理域、HBM 或 DDR 容量不足的行保留原因。
- 健康侧采用均衡代表卡的解析筛选，每类算子按计算/HBM 屋顶线计服务时间。通信输出每卡每步的端点发送字节，按 CP、EP、两类 FSDP 和 DP 分开 SU/SO。均匀路由、对数启动轮数、FlashAttention 与 MegaMoE 等分块的理想流水窗口、争用后可保留的重叠比例均为假设。单层/多层预取改变在途缓冲与可隐藏的 AllGather。均匀层模型中加深预取未必再缩短步时。
- 峰值按同时预留的权重、梯度、主权重、Adam、检查点输入、路由、KV、预取及运行时缓冲求和，与 85%～90% 的物理 HBM 准入线比较。HBM+DDR 同时计 DDR 容量、双向搬运与设备 staging。关注 HBM 减配引起的 OOM 转折及相同容量下 DDR 的净收益。
- 先用 2T 或可测规模的原生 `simulate`、`training-scaling` 取得逐算子时延、关键路径、HBM 峰值和 SU/SO 分项，按实际 HCCL/msprof 的消息尺寸和拓扑检查覆盖。把匹配的有效速率除以同口径峰值填入对应硬件的 `calibrated_efficiencies`，附 `calibration_source`。将拟合样本与留出点分别归档。十万卡解析扫点的误差需由独立实测或代表子网验证。[运行时拟合](runtime-fitting.md) · [跨规模原生验证](training.md#跨规模训练验证)

## 故障、指标与交付

TTR = 净保留 token 折合的健康训练秒数 / 总墙钟秒数。墙钟包含故障、恢复、检查点与回滚。Effective MFU = 健康 MFU × TTR。按实际参训卡数报告健康 MFU，同时给出装机口径有效 MFU，将备卡和空闲卡计入资源成本。单卡吞吐 = 有效 token / 步时 / 参训卡，单卡有效吞吐再乘 TTR。两类线性度分别除以同模型、同数据桶和本地长度的 950DT 千卡 SU 基线。如果千卡不可行，采用候选域内最小可行规模，报告保留尝试记录。

3 分钟是卡或主机故障在备资源和同代状态可用时、从故障到可以重新训练的快恢参考。弱扩展算例按单卡换备把 180 秒拆成检测 15 秒、切换 60 秒、建链 60 秒、读回状态 45 秒。原卡维修另计 600 秒；无备且需原地恢复时，这组输入得到 720 秒就绪。MTTR 扫描采用相同备卡档。进程退出、整 SU 失效、网络降速各自在 `recovery.fault_timings` 填检测与修复时间。示例给 SO 资源 60 秒、剩余带宽 75% 的扰动，训练吞吐由受影响的通信推算。这些均为敏感性输入。[研究配置](../../../examples/training_weak_scaling_10t.yaml) · [故障范围与公开测量条件](training-faults.md)

比较同一入选布局时，`local_fixed` 等原 DP 成员到齐，`local_fixed_reshuffle` 让健康域多做 microbatch 保持每步 batch，`local_elastic` 让健康域保持原工作量并缩小 batch。三者共用 FSDP、EP、排卡、调度和物理故障日历。弱扩展代表步采用每域梯度累积 1 轮；重分配时根据候选的前反向算子和已暴露 CP/EP 时延估计随轮数增长的部分。报告分别核对首次有效提交、满编资源就绪、首个满吞吐步和降级期时长。需要多轮累积或非零重分配开销时，用同一候选的健康步时、完整恢复单元与每单元每步 token 运行通用研究入口。[三种 DP 策略及可运行配置](training-reliability.md#hsdp-域隔离与外层-dp-更新)

拆解 Step、进程、全组重启或 SDC 可信恢复时，使用 `training-reliability` 的 `tiered` 策略和实际 Host 分片与并发带宽。逐资源计算慢卡或慢链路影响时，改用含训练图的原生 `simulate`。[分级恢复与时延依据](training-reliability.md#按根因选择恢复动作)

交付入口是 `report.html`。原始 `study.json` 记录获选配置、各 FSDP 档、失败原因、算子与通信时延、HBM 构成、故障事件和时间账本。`candidates.csv` 保留逐候选结果。输入快照、源码指纹和 `reproduce.py` 随报告保存。用对照表给出优化前后 Effective MFU 与百分点差，说明实际峰值、布局是否重选、是否改变批量。没有价格时给出装机资源与等峰值有效性能。具备购置、电耗或卡时价格时再计算每单位成本保留的 token。

50T、100T 的 `trend_activation_fractions` 给出可替换的激活比例区间。`trend_projections` 先算参数矩阵 FLOPs/token 和一份训练状态字节，再以本次 10T 获选布局为锚。保持密集/路由参数份额和分片不变时，FSDP/DP 字节按参数规模比放大；保持上下文、层数、宽度和 Top-k 时，CP/EP 字节保持锚点值。SO 字节除以锚点步时得到平均带宽下界。固定装机与单元故障率时，根因事件率沿用锚点，保存时间按相同存储带宽外推。若远期路由扇出或结构有依据，应分别扰动这些假设。该表不预测远期 MFU。

<!-- provenance: supernode-modeling/v1/1a115697daa75c59a04fe53a2ebeac71 -->
