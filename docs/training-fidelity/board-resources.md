# 训练 DAG 的板内资源竞争

在调度清单中增加 `board`，每个代表卡分别调度矩阵核、向量核、搬运引擎、缓存、片内互联与 HBM。省略该字段沿用原始路径。`board: {}` 采用均匀的本地放置，是检验拆分资源本身的对照组。

## 从合成示例复跑

从仓库根目录运行。该图为一个训练块，输入无实测算子耗时。清单里两类卡有不同的文档长度，带宽与 die 亲和性均为示例假设。

```powershell
python skills/supernode-modeling/scripts/run_training_dag.py examples/training_dag_precision.yaml --graph examples/training_dag_synthetic.yaml --schedule examples/training_dag_board.yaml --ports examples/training_dag_ports.yaml -o outputs/dag-board
```

对照实验建议保留其余调度配置和硬件参数，每次只改一项。

1. 移除 `board`。记录各端点字节、计算与通信覆盖、各卡结束时刻。
2. 设置 `board: {}`。AIC 与 AIV 改用各自容量，同流 FIFO、数据依赖与单核服务下界仍然有效。
3. 只改 HCCL 或本地复制的亲和性。对比同 die、异 die、地址交错，核对每条桥接路径的远端流量。
4. 若设备资料对分析器输出速率的作用范围没有定论，再单独比较 `ascend_out_scope` 的两种取值。不能凭整步误差决定实际口径。

## 单位与速率

| 配置 | 含义 |
|---|---|
| `rate_scope` | 默认 `chip`，显式给出的每项板内吞吐按整卡总量均分到各 die。`die` 表示所给速率供每个 die 独立使用。来自研究清单的芯片级速率不会因此重复放大。 |
| `ascend_out_scope` | 仅解释 `ascend.out_Bps`。默认 `chip`。若该参数明确为单 die，可选择 `die`。在局部算子估计前，先乘 `compute.dies`，再受 `hardware.hbm_Bps` 限制并应用一次 HBM 效率。原始输入清单不会被改写。 |
| `hbm_Bps`、`hbm_read_Bps`、`hbm_write_Bps` | 有效读写总量上限与两个方向各自的上限。默认总量还受单卡算子模型已解析的有效带宽限制。 |
| `streaming_parts`、`streaming_scope` | 可选的双缓冲搬运部件名，以及 OUT 允许读写重叠的范围。默认没有流式部件。 |
| `mte1_Bps`、`mte2_Bps`、`mte3_Bps`、`fixpipe_Bps` | 有效搬运速率。省略时按每核每周期字节、参与核数和时钟计算。MTE3 在 Ascend 下另计每核的向量子核数，通用配置以 MTE2 的能力代替。 |
| `sdma_Bps` | 每秒可读写的**总字节**，按一次读和一次写计量。默认用两倍单向端点注入上限作对称收发假设。 |
| `l2_Bps`、`noc_Bps` | L2、片内 NoC 的有效读写总速率。缺省使用研究清单中的整卡值。 |
| `inter_die_Bps` | 一张卡的所有 die 共用的桥接总速率，始终按整卡计。缺省使用 `compute.inter_die_Bps`。 |

例如两颗 die、标称 4.0 TB/s、效率 0.8、分析器输出速率 1.6384 TB/s 时，整卡口径给出 1.31072 TB/s，单 die 口径给出 2.62144 TB/s。两个值均为基于配置的有效上限，不代表设备实测。仅提高板内某个资源的上限不能绕过原有的算子服务、带宽或传输下界。

## 双缓冲读写

启用 Ascend 分析器和至少两组输入缓冲后，可给已知按块搬运的向量子操作声明读写流水。每个名称须在图中出现，按子操作名全图匹配。只适用于已声明读写量的向量 Work、方向可推导的转置和量化，路径须为 MTE。

```yaml
board:
  streaming_parts: [TensorMove, Transpose, DynamicBlockMxQuant]
  streaming_scope: program
```

令读、写总量为 R 和 W。每个 AIV 将 UB 等分为输入和输出区，再按缓冲组数划分单块容量。将较大方向的字节数除以所有 AIV 单块容量之和，向上取整得到波数 n，至少为 1。假设工作量均匀分块，第一块读入和最后一块排空保留，OUT 需求为 `max(R, W) + min(R, W) / n`。小张量只有一波时仍计 R + W。模型同时检查 HBM 实际总量、两个方向、L2、NoC 和 MTE，使用最紧的约束。HBM 的字节账本没有减去重叠部分。

- 默认的 `program` 只允许同一部件的匹配读写重叠。其余本地算子与通信传输仍按读写总量竞争 OUT。每个 die 在 `board.resources` 下单列 OUT 需求，单位为等效服务字节。
- `board` 用于对照整个板卡都能并行读写的假设。不同任务可同时使用读写两个方向，取消额外的共享 OUT 约束。普通算子配方原有独占服务仍保留。

两组情景都将物理总量限制在硬件 HBM 带宽乘效率以内，每个方向仍受已解析的 OUT 速率限制。省略 `streaming_parts` 时沿用原有带宽模型。波次对应均匀分片的近似，不能由此推断现场的 UB 分配或跨核同步。

## 放置与记账

`compute`、`hccl`、`ep` 分别设置本地计算、外部集合通信、融合 EP 的默认放置。`operations` 以图里的 `op` 为键，`parts` 以当前启用的子操作名称为键。优先顺序为子操作、操作、类型，选中的整条规则替换下层规则。没有命中的操作或子操作会被拒绝。

- `engine_dies` 指定执行或 DMA 引擎，`read_dies` 与 `write_dies` 指定 HBM 所在 die，编号从 0 开始。各掩码内等量分摊。省略引擎掩码时使用全部 die，省略读或写掩码时沿用引擎掩码。
- `mapping: local_first` 在每个 die 上优先匹配本地需求与本地 HBM，只对多出的需求计桥接。`interleaved` 假设地址归属和请求者独立。双 die 等量交错时一半字节穿过桥。远端字节经过请求端和内存端的 NoC，经过一次桥，HBM 只在内存端收费。
- `path: auto` 下本地计算走 MTE，通信走 SDMA。可明确选择 `mte` 或 `sdma`。只有无算术的复制才能切换到 SDMA。SDMA 默认旁路 L2，`dma_uses_l2: true` 可改成经过 L2。板内按有效载荷计费，线上的包头不会变成用户张量的读写。
- 完整物理发送腿按源端 HBM 读取一次、目的端 HBM 写入一次。对称端点图保留原先的两倍发送量口径。单次调度同时受各资源约束，跨层经过同一批数据不能把容量下界逐项相加。
- GEMM 按实际输出精度判断写回量，考虑面板复用后的 MTE2 与每个矩阵分块的 MTE1 读量。向量输出走 MTE3，直接矩阵写回走 FixPipe。融合算子沿用阶段中的矩阵、向量与访存账本。没有逐段输入输出方向的聚合算子或手工指定总字节的辅助核按读写各半估计。

## 结果核对

在 `summary.json` 的各级结果中查看 `board.ranks` 与 `board.resources`。前者按卡报告 HBM 读、写、远端访问、方向估计量和最重资源；后者按卡、die、资源给出需求、容量和物理下界。AIC/AIV 使用等效整卡秒，其他资源使用字节。`utilization` 为需求除以容量和全局墙钟的乘积，表示整个窗口内的平均容量占比，不能当作硬件计数器或逐时段的满载率。L0 只给出下界。板内最重负荷可能来自较晚结束的另一类卡，主卡工作量账本仍只统计主卡。

直连、异 die 与交错读写应先拿相同张量做独立微基准，再增加与集合通信并发的测试。需要核对操作实现、输入输出别名、实际读写字节、die 与 DMA 亲和、L2 命中、读写方向和通信类型。此模型为分层流体约束，尚未重放跨算子缓存替换、物理地址轨迹或逐时钟指令。


<!-- provenance: supernode-modeling/v1/ec94c86babf75bcea4336948c2597ee5 -->
