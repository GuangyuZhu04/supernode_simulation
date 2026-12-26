# 用 CANN NPUSim 分析 Ascend 950 芯片流水

先选证据。目标 kernel 有 CA 报告时，用[报告导入器](npu-simulator.md)核对同一次 launch 的设备窗口。只有 shape 或分块方案时，用下方参数做解析对照。实机误差仍需同 SKU、同实现、同负载的留出测量。

本页依据 CANN [npu-simulator 0.8.0](https://gitcode.com/cann/npu-simulator/blob/540f1ade80bdaa20d4b88eeb3916bb20a4271bc1/README.md) 的 `540f1ade80bdaa20d4b88eeb3916bb20a4271bc1`。这里的 `v100` 是该版本 Ascend 分析后端的架构标识。公开代码给出了分析器采用的模型参数和统计规则。芯片仿真执行仍依赖 Toolkit 的 camodel 与采集库。不能由这些表确定每个 950PR/950DT SKU 的实际可用资源，也不能外推到 910、970 或其他架构。

## 先跑一个能核算的 BF16 算例

仓库根目录执行，无需安装 CANN。第二次只改变输入缓冲数。

~~~powershell
$skill = 'skills/supernode-modeling'
$work = "$skill/assets/npusim-v100-bf16.tile.json"
$out = 'outputs/npusim-v100'
python "$skill/scripts/build_tile_pipeline.py" $work -o "$out/double.json"
$single = Get-Content -Raw $work | ConvertFrom-Json
$single.input_buffers = 1
$single | ConvertTo-Json -Depth 8 | Set-Content -Encoding utf8 "$out/single.input.json"
python "$skill/scripts/build_tile_pipeline.py" "$out/single.input.json" -o "$out/single.json"
~~~

[算例输入](../assets/npusim-v100-bf16.tile.json) 为合成 BF16 GEMM，M/N/K 为 896/640/1024，tile 为 128/128/64。35 个输出 tile 分成 32 核和 3 核两波，每个输出有 16 个 K 片。无跨 tile 复用，模型共计 1,174,405,120 ops、18,350,080 B 读、1,146,880 B 写。双缓冲每核需要 L1 64 KiB、L0A/B 各 32 KiB、L0C 64 KiB。

| 输入缓冲 | 模型周期 | 设备窗口估算 | 平均 Cube 利用率 | MTE2 ∩ Cube / 并集 | MTE1 ∩ Cube / 并集 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 单缓冲 | 26,912 | 16.310 μs | 16.65% | 23.92% | 0% |
| 双缓冲 | 23,072 | 13.983 μs | 19.42% | 23.83% | 2.75% |

核对第一波每个 K 片的搬入时间。32 核合计 1,048,576 B，共享路径需要 1,056 周期，高于单核 MTE2 的 256 周期。尾波 3 核仅需共享路径 99 周期，转由单核搬入速率限制。双缓冲允许 L1、L0 槽交替复用，每波少等 `15 × 128` 周期，工作量不变。MTE2 与 Cube 的重叠率略降仍能缩短总时长。用 `timeline` 核查相邻 K 片依赖，避免把任何一条流水占用率当成优化目标。表中结果只验证[同步波次模型](tile-pipeline.md#与-npusim-的-aic-流水对照)。

## 将公开分析器参数映射到仿真

| 作用域 | v100 参考 | 项目用法与限制 |
| --- | --- | --- |
| AI Core / 时钟 | 32 个参考核，每个 ID 区分 AIC、AIV0、AIV1。架构频率 1.65 GHz | 独立 GEMM 的 `active_cores` 是参与矩阵计算的 AIC 数。CA 时间取该次报告或 DB 记录的频率。不要把核号数、子核数、blockDim 和物理设计总核数互换 |
| 每核存储 | L1 512 KiB，L0A/L0B 各 64 KiB，L0C 256 KiB。每个 AIV 的 UB 映射 256 KiB | 样例用完整映射容量作为上限。真实 tile 应扣除常驻数据、对齐、缓冲和预留。UB 要核对 DCache 划分。`OUT_SIZE_BYTES` 是分析器映射常量，不能当作整卡 HBM 容量 |
| Cube | Speed of Light 表按 16/8 位分别取 4096/8192 MAC 每周期。Roofline 整片 FP16/BF16 为 432 TFLOP/s，INT8/FP8 为 864 TOP/s | 一次 MAC 计 2 ops，BF16 单 AIC 取 8192 ops/cycle，32 核 × 1.65 GHz 约 432.54 TFLOP/s。整片峰值不能再次乘核数 |
| 精度分歧 | Roofline 的 FP32 为 26 TFLOP/s，TF32/HF32 为 216 TFLOP/s。另一表对 f32 取 512 MAC/cycle | 后者按 2 ops/MAC 推得约 54.1 TFLOP/s，与 26 不一致。[DavidV100 微基准](david-v100-microarchitecture.md) 严格 FP32 给出的是 512 **ops**/cycle。分开保留，不自动换精度或套用 BF16 算例 |
| 矩阵搬运 | OUT → L1 为 128 B/cycle。L1 → L0A、L1 → L0B 各 256 B/cycle。L0C → FixPipe 为 512 B/cycle，写 OUT 为 128 B/cycle | 算例按 MTE2 128、MTE1 合并 256、FixPipe 写出 128 计算。MTE1 假设 A/B 串行，只有实现证明双路并发且流量平衡才比较 512。不要把 FixPipe 入口速率当写出速率 |
| 向量路径 | 每个 AIV 的 OUT ↔ UB 各 128 B/cycle，UB → SIMD 512、SIMD → UB 256 B/cycle，UB ↔ SIMT 各 128 B/cycle。分析器 SIMD/SIMT 峰值 IPC 为 2/4 | 核对 SIMD、SIMT、加载、运算、存储的实际指令。IPC 不等于 ops/cycle。不要把两个 AIV 的单向上限加成整卡带宽 |
| 共享路径 | `peak_bandwidth_map` 的 OUT 为 `1.6 × 1024`，L2 为 `5.3 × 1024` | 示例按 Speed of Light 的 OUT 换算乘 `10⁹`，把 OUT 视为无复用时的共享 HBM 约束，L2 沿用同一换算假设。二者都需实测有效带宽替换。不要混用下文 summary 的二进制单位 |

主要来源为[架构常量](https://gitcode.com/cann/npu-simulator/blob/540f1ade80bdaa20d4b88eeb3916bb20a4271bc1/npusim/prof/src/common/biprof_constants.py)、[每条路径的峰值与 B/cycle](https://gitcode.com/cann/npu-simulator/blob/540f1ade80bdaa20d4b88eeb3916bb20a4271bc1/npusim/prof/src/arch_diagram/constants.py)、[Roofline](https://gitcode.com/cann/npu-simulator/blob/540f1ade80bdaa20d4b88eeb3916bb20a4271bc1/npusim/prof/src/backend/analyzers/roofline_analyzer.py) 和 [Speed of Light](https://gitcode.com/cann/npu-simulator/blob/540f1ade80bdaa20d4b88eeb3916bb20a4271bc1/npusim/prof/src/backend/analyzers/speed_of_light_analyzer.py)。使用时记录源版本、替换字段与假设，保持算例 `assumed` 身份。

## 从报告定位差异

用 `build_npu_sim_calibration.py --analyze` 输出的 `diagnostics` 与分块报告 `stage_diagnostics` 对照。先统一 dtype、局部 M/N/K、补齐、输出格式、核范围、tile、缓冲、缓存状态和时钟。若模型与实际实现不符，先记录差异，再比较时长和流水。缺失、null 和数值 0 分开处理。

| 观察 | 先核对的证据和实验 |
| --- | --- |
| 平均利用率低或尾核过长 | `kernel_db.core_span_gap` 比较物理核，`cores[].subcore_span_gap` 比较同核 AIC/AIV。差异取 `(最长跨度 − 最短跨度) / 最长跨度`，不足两项或最长为零时不可用。上游以 10% 提示排查。跨度包含空闲，等长但错开启动也会有等待。按 blockDim、尾 tile、专家负载逐项对照 |
| CUBE 忙时与模型偏差大 | `chip_diagnostics.pipeline_activity` 的 `mean_busy_cycles_approx` 用已舍入的均值乘总周期。`utilization_range` 是 max−min。`sample_count` 为逐核样本数，未给数组时留空。样本数与 DB 核号数不一致会提示，序号不能直接当核号。对比补齐、MTE1 槽等待和读路径实际粒度 |
| 计算与搬运交替 | `pipeline_overlap` 只汇入两侧均有活动的核，先各自合并区间，再算 `Σ交集 / Σ并集`。AIV 重叠中的 VEC 用 PUSHQ 窗口，和 SIMD/SIMT 指令忙时口径不同。固定工作量比较缓冲深度、SET/WAIT_FLAG 和 GET/RLS_BUF。上游键 `AIV1_SCALAR_vs_AIV0_VEC` 实际配对 AIV1 的 VEC，保留原键并查 trace |
| 读写带宽异常 | 两后端的路径 `total_gbps` 均按 `路径字节 / DB 中不同核号数 / 设备窗口秒 / 2³⁰` 计算。`chip_diagnostics.path_Bps_per_observed_core` 乘回 `2³⁰`。BiProf 用此速率除以参考峰值，prof_demo 的利用率另用首末指令跨度作时间分母。不要用 `avg_transaction_gbps` 乘事务数代替整卡速率，OUT 也可能由 L2 服务 |
| 向量或同步疑似受限 | `ub_traffic_ratio` 是 `(RVECLD + RVECST) / RVECEX`，可大于 1，分母为 0 时上游填 0。配合 VF 的执行、访存 IPC 与 stall，核查寄存器、UB 访问和依赖。prof_demo 中 ICache refill 的 0/null 和部分 VF 周期的 0 是占位值，不能证明无停顿 |
| 非连续 UB 访问冲突 | 对同一条 RV_VGATHER2、RV_VSCATTER、SIMT_LDS 或 SIMT_STS，分析器按 `block = 地址字节数整除 8`、`group = block mod 32` 分组。同组不同 block 去重，最大组计数减 1。例如地址 0、4、256 的冲突数为 1。该统计不能直接折算成等待周期，也不能替代 SIMD 端口实验或分级训练的 Bank 模型 |

核读依据包括[物理核口径](https://gitcode.com/cann/npu-simulator/blob/540f1ade80bdaa20d4b88eeb3916bb20a4271bc1/npusim/prof/src/backend/hints/small_grid_hint.py)、[核间拖尾](https://gitcode.com/cann/npu-simulator/blob/540f1ade80bdaa20d4b88eeb3916bb20a4271bc1/npusim/prof/src/backend/hints/tail_effect_inter_core_hint.py)、[核内拖尾](https://gitcode.com/cann/npu-simulator/blob/540f1ade80bdaa20d4b88eeb3916bb20a4271bc1/npusim/prof/src/backend/hints/tail_effect_intra_core_hint.py)、[BiProf 带宽](https://gitcode.com/cann/npu-simulator/blob/540f1ade80bdaa20d4b88eeb3916bb20a4271bc1/npusim/prof/src/backend/analyzers/arch_diagram_analyzer.py)、[prof_demo 带宽](https://gitcode.com/cann/npu-simulator/blob/540f1ade80bdaa20d4b88eeb3916bb20a4271bc1/npusim/prof_demo/analysis/bandwidth.py)、[UB 冲突](https://gitcode.com/cann/npu-simulator/blob/540f1ade80bdaa20d4b88eeb3916bb20a4271bc1/npusim/prof/src/backend/analyzers/david/shared_bank_conflicts_analyzer.py) 和[两个后端的 summary 源码](npu-simulator.md#固定来源)。

回到系统级仿真时，保留同一逻辑工作量、HBM 账本与外层争用。分别对比基础模型、解析流水、匹配到的 CA 窗口。只有同一实施条件下的独立实测能验证性能误差。大规模 [training-fidelity](training-fidelity.md#l2-分块与分包) 另用 FP8 样本，需要独立校准。

<!-- provenance: supernode-modeling/v1/eb4be4373cb450d1b2dcbe850e9b1fc2 -->
