# 从硬件微架构到 GEMM 分块流水

本页用于逐波回放一个已知实现并绑定原生 trace。大规模 MoE 的跨核缓存复用估算、向量微操作与 HBM 行访问使用 [`training-fidelity` 分级模型](training-fidelity.md)，按局部样本和重复次数推算。

针对已知实现的单次矩阵乘 `C[M,N] = A[M,K] × B[K,N]`。用核数、时钟、片上容量和各级带宽推导不同 tile 与缓冲方案的周期、实际字节和依赖。先确认算子形状、精度、编译路径及计时边界。仅有峰值 FLOPS 时保留原 roofline，未知值可用明确标注的假设做敏感性分析。

## 双卡联合对照

从仓库根目录运行。先检查两卡上 forward Output 的父事件。以下示例用 `npu0` 的事件选定匹配条件，同形状的 `npu1` 也会匹配。

```powershell
$skill = 'skills/supernode-modeling'
$case = "$skill/assets/packet-training.synthetic.yaml"
$out = 'outputs/packet-tile-demo'
python "$skill/scripts/build_operator_trace.py" $case --list --kernel output --phase forward
python "$skill/scripts/build_tile_pipeline.py" "$skill/assets/tile-pipeline.synthetic.json" -o "$out/tile.json" --operators-output "$out/ops.json" --kernel output.gemm --trace-id synthetic-output
python "$skill/scripts/build_operator_trace.py" $case --event-id train.s0.p0.forward.m0.l0.npu0.Output --operators "$out/ops.json" --resolved -o "$out/joint.json"
python -m supernode_sim validate "$out/joint.json"
python -m supernode_sim simulate "$out/joint.json" -o "$out/joint"
```

只研究计算时，生成器仅需工作量和 `-o`。输出的 `tile.json` 记录调度，`ops.json` 用于绑定。`--resolved` 将已有配置和绑定结果写为新的完整场景，默认则输出[校准片段](operator-traces.md#绑定来源明确的算子列表)。不要将整个流水报告复制进场景。

在 `joint.json` 的独立副本中按下表保留开关，移除 trace 时一并移除对应的 `sources["hardware.kernel_traces"]`。对每份配置运行普通 `simulate`，核对 `metrics.step_time_s`。以下是当前双卡合成输入的算术检查值。其他输入需重新运行。

| 场景 | `hardware.packet_simulation` | `hardware.kernel_traces` | 步时 μs |
|---|---|---|---:|
| 基线 | 移除 | 移除 | 771.872 |
| 仅分包 | 保留 | 移除 | 774.816 |
| 仅分块 | 移除 | 保留 | 773.152 |
| 联合 | 保留 | 保留 | 776.096 |

联合结果应有 `model_metadata.operator_trace.matched_events = 2`、`resource_modeled_operations = 2`，并完成 [56 包和 224 次逐跳发送](packet-simulation.md)。用 `联合 − 仅分包 − 仅分块 + 基线` 检查交互项。此例近零，计算通信重叠、准入或关键路径发生变化时可能非零。更细模型与基线的时延差不能当作精度提升。

## 怎样准备硬件和工作量

以 [tile-pipeline.synthetic.json](../assets/tile-pipeline.synthetic.json) 为字段模板。独立文件描述具体 GEMM，场景中的 `hardware.npu` 仍控制整卡峰值和同其他算子、通信共享的 HBM。

| 输入 | 采用依据 |
|---|---|
| `hardware_name`、`source`、`dtype` | 硬件名和计算精度需与目标 trace 一致。来源记录 SKU、软件版本、实现、时钟和测量口径。支持 bf16、fp16、fp32、fp8、int8，假定 A、B、C 同类型，L0C 累加器 4 B。 |
| `matmul.{m,n,k}`、`tile.{m,n,k}` | 填并行切分后的本地维度和实际编译分块。模型以每核一个输出 tile 为单位，沿 K 累加。核实编译器支持该分形、对齐和布局。 |
| `input_buffers`、`epilogue_cycles_per_tile` | 1 或 2 个循环槽，同时用于 L1 与 L0A/B。可选尾处理周期按输出 tile 计，默认 0。 |
| `hardware.clock_hz`、`active_cores`、`cube_ops_per_cycle` | 同一时钟域，填写实际参与矩阵计算的核数、每核每周期执行 ops。一次乘加计 2 ops。 |
| `mte2_bytes_per_cycle`、`mte1_bytes_per_cycle`、`fixpipe_bytes_per_cycle` | 硬件对象内的单核有效搬运速率，按实际方向、对齐和粒度取值。 |
| `hbm_Bps`、`l2_Bps` | 硬件对象内的整芯片共享带宽，单位 B/s。核对读写混合与参与核范围，勿再次乘核数。 |
| `l1_bytes`、`l0a_bytes`、`l0b_bytes`、`l0c_bytes` | 硬件对象内的每核可用字节，扣除其他常驻占用。超出容量时改 tile 或缓冲数后复跑，模型不自动估计 spill。 |

## 从数据路径检查时序

1. 按行优先分配输出 tile，每波最多 `active_cores` 个。末波使用剩余核数。同一波各核同步，跨波先排空。以 tile 维度 `m,n,k`、元素字节 `b` 和槽数 `d` 核对每核 L1 需求 `d × (m+n) × k × b`，L0A/B 分别需要 `d × m × k × b`、`d × n × k × b`，L0C 需要 `4 × m × n`。
2. 每个 K 片先由 MTE2 经 HBM/L2 读有效 A、B 到 L1，再由 MTE1 按补齐尺寸送 L0A/B，Cube 计算完整 tile，L0C 保持部分和。MTE1 读完方可重用对应 L1 槽，Cube 完成方可重用对应 L0 槽。同一流水段串行，不同段在依赖允许时重叠。所有 K 片完成后执行可选尾处理，再由 FixPipe 写回有效 C。
3. 各段周期向上取整。MTE2 和 FixPipe 取最忙单核搬运与全波共享 HBM/L2 耗时的最大值。默认没有跨 tile 缓存复用。核对 `accounting` 中的有效、执行、补齐 ops 和各层字节，查看 `stage_busy_cycles` 及按发射顺序保留的前 128 条 `timeline`。各段忙时有重叠。
4. 合成示例为 BF16 的 8×32×16，tile 为 8×8×4。4 个输出 tile 分两波，每波 4 个 K 片。双缓冲需要 `2 × (32 + 16 + 4 × 128 + 32) = 1184` 周期，125 MHz 下为 9.472 μs。改成单缓冲为 1280 周期。两者均有 8192 有效 ops、2048 B HBM 读和 512 B 写。实际补齐与重读会随形状变化。

## 与 NPUSim 的 AIC 流水对照

回放结果的 `stage_diagnostics` 用 `AIC_MTE2`、`AIC_MTE1`、`AIC_CUBE` 和 `AIC_FIXP` 标注四段。`modeled_aic_count` 取分配核数与输出 tile 数的较小值。每波按实际参与核数加权，未参与尾波的核在该波记为空闲。`pipe_utilization.pipeline_util_summary.*.mean` 为累计核忙周期除以实际用过的不同 AIC 数与总周期的乘积。`stage_busy_cycles` 则按波累计，部分波时不能直接除以总周期取得平均利用率。

`pipeline_overlap` 先在同一核上分别合并各流水的区间，再用各核交集长度之和除以各核并集长度之和。统计覆盖整个调度，`timeline` 截断不影响它。当前模型总在 Cube 完成后排空 FixPipe，因此两者重叠为 0。实际 CA 的正重叠可用来检查跨 tile 写回或预取假设。核对 [v100 单双缓冲算例](npusim-v100.md) 时保留模型标识 `lockstep_wave_estimate`，明确区分模型与仿真器指令统计。

## 绑定与校准边界

生成器将有效 ops 写入 `flops`，仅 HBM 读写写入 `memory_bytes`，将补齐计算和各段归一化服务秒写入 `resource_demands`。独占流水周期除以时钟形成 `dependency_floor_s`。父算子原启动成本保留。服务需求、依赖和原计算/HBM 约束取最大值，外层争用由事件引擎处理。外部竞争不会逐周期回放到核内每个槽。

绑定时核对父算子 FLOPs 守恒、HBM 不少算、硬件和 dtype 一致、phase 与实现匹配。相同 FLOPs 可能对应不同矩阵，必须另核对本地 M/N/K。多 GEMM 或含向量、归约的组件先构造完整[子算子列表](operator-traces.md)，按实际路径描述 UB、向量、Scalar 或同步需求，避免用单个 GEMM 覆盖整个组件。

流水回放在输出里标为假设，未实现指令模拟、缓存命中推断、bank 冲突、跨波预取或 split-K。用留出的尺寸、尾块和单双缓冲组合逐项核对周期、字节和端到端误差。参阅 [DavidV100 微基准适用范围](david-v100-microarchitecture.md) 和 [NPUSim 报告](npu-simulator.md)，不要跨芯片沿用常数或给同一段设备执行重复计时。

<!-- provenance: supernode-modeling/v1/0d1f7d5585bf5d7c92008239cf11ed91 -->
