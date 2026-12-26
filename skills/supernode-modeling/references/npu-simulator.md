# 将 NPUSim 算子仿真接入超节点模型

本入口读取 CANN NPUSim 已生成的单次 kernel 报告，将 CA 模式的设备执行窗口绑定到已展开子算子。它不编译 Ascend C、不运行 NPU/仿真器，也不从指令轨道重建硬件调度。先按 [operator-traces.md](operator-traces.md) 描述真实算子链和实现身份，再导入对应报告；一个 Add/MatMul kernel 的时间不能直接替换整个 Dense、Attention 或 MoE 组件。

仅有芯片名称、想估算 GEMM 或对比 CA 流水时，先看 [Ascend 950 的 v100 参考参数、可跑算例与诊断](npusim-v100.md)。多机分级训练走 [training-fidelity 的 CA 目标](training-fidelity.md#将真实-ca-报告绑定到分级训练)，与本页的原生事件共用采集校验，目标结构不同。

## 选择证据和运行模式

- 当前核读的 NPUSim 0.8.0 以 `--sim_mode ca` 做时序仿真，默认 CA。`--sim_mode pv` 仅做功能验证。旧版可能用 `--pv`。即便 PV 产生文件也不能导入性能 profile。
- `evidence_kind: simulator` 表示真实仿真器报告；示例与人为构造报告必须使用 `synthetic`。这两类都不能标为硬件实测：导入器拒绝 `source.status: measured`。
- `source.status` 描述来源渠道（`assumed/public/user`），与 `evidence_kind` 分开。公开示例不因 `public` 自动变成实测；`source` 的结构为 `{status, description, uri?, revision?}`。
- `--analyze` 的证据类型保持 `unspecified`。可用它核对单位、流水和采样范围，不能据此认定 CA/PV 模式、正确性、全核采集或算子身份。缺频率时仍可看周期，时长留空。

## 在 CANN 环境采集

记录实际 toolkit、NPUSim 版本/修订、目标 SoC、编译选项及设备 ELF 的 SHA-256。保持输入 shape、dtype、format、tiling key、blockDim、kernel binary 与拟绑定子算子一致。正确性由调用程序对 golden 结果验证，保留输入及比对日志；命令返回零或生成 summary 本身不能证明数值正确。

以下命令在安装了对应 CANN/NPUSim 的主机执行，`/path/to/operator_app` 是已经编译的算子应用：

~~~bash
npusim --help
npusim record --help
npusim report --help
npusim record /path/to/operator_app -s Ascend950 -o ./capture -n all --sim_mode ca --gen-report
# 未自动解析时，显式指定本次运行目录：
npusim report -e "$RUN_DIR" -o ./analysis -n all
~~~

先核对本机帮助、`which -a npusim` 和 `python -c "import npusim; print(npusim.__version__, npusim.__file__)"`。旧版命令名为 `cannsim`。保留完整命令与日志。`RUN_DIR` 设为本次实际生成的 `capture/npusim_…` 目录。确认运行正常结束，超时也可能留下部分文件。选择同一芯片、同一 launch 的一份报告，避免通配符误取多个 kernel。

| 当前后端 | 单卡报告目录，默认位于 `report/results/` 下 | 频率来源 |
| --- | --- | --- |
| BiProfRunner（优先） | 如 `0000_vector_add_reports/summary.json` | 核读版的 `get_kernel_summary_info` 只写周期、指令数与活跃计数。缺频率时配对 `record/` 中的单 launch DB |
| prof_demo（回退） | 如 `kernel_0000_vector_add_reports/summary.json` | 通常有 `kernel_info.frequency_ghz`。可另给 DB 交叉核对 |

`record -n` 控制采集核范围，`report -n` 控制报告核范围。0.8.0 的普通 CLI 默认可能只记录或报告 core 0。两处都指定 `-n all` 并保留日志，报告阶段无法补回漏采指令。核对 `ai_core_active` 原值、DB 中不同物理核 ID、子核类型和 `per_core` 样本数。四者可能不同。导入器不读取采集日志，不能用 `imbalance_ratio=1` 证明全核均衡。

**同一份 summary 的各项统计可能覆盖不同的核。** 用上游两核合成库在 prof_demo 只报告 0 号核时，流水利用率只剩 AIV0 样本，但 `bandwidth` 和 `pipeline_overlap` 仍含另一核的 AIC 数据。缺失的 Cube 流水不能补零。需要解释全核差异时，从同一个完整 DB 重新生成全核报告。

较早的 ops-math 文档描述 Ascend950PR/950DT、单卡 0、AI Core 计算场景。0.8.0 README 列出 Ascend 950 系列及 aarch64/x86_64，另有多卡通信 mock 流程。多卡数据按 `record/chip{N}/` 与 `report/chip{N}_result/` 分开。本入口仅接收单卡本地计算子算子，不能把 MC2、HCCL mock 或多个 rank 的总时间导入本地 kernel。

## 配对单次 launch 的数据库

下面的 `$summary`、`$db`、`$case` 和 `$manifest` 指向用户本次选定的实际文件。先做独立诊断，再用已核实的 manifest 导入。

~~~powershell
$tool = 'skills/supernode-modeling/scripts/build_npu_sim_calibration.py'
python $tool --analyze --summary $summary --kernel-db $db -o outputs/npu-sim/inspection.json
python $tool $case --summary $summary --kernel-db $db --manifest $manifest -o outputs/npu-sim/calibration.json
~~~

- `--kernel-db` 读取单个静态 SQLite 文件。支持 `arch=v100` 或 `ascend950pr_9599`、`contract_version=6/7`，需要 `KernelInfo` 和 `ExecutedInstructions`。采集完成后使用自包含快照。带非空 WAL 或回滚日志时先取得一致快照，不删除日志。
- 核对周期、指令计数、`ai_core_active` 和已有频率。summary 省略频率时只从 DB 的 `KernelInfo.frequency_ghz` 补充，见 `frequency_source`。显式无效值、两处不符均报错。两者都没有可用频率时不能绑定。禁止用 1.65 GHz 架构参考值补写报告。
- 在校准 manifest 中增加 `kernel_db` 对象，含 `sha256`（整个 DB 的小写 SHA-256）、`launch_id`（非负整数）、`expected_core_ids`（本次预期活跃的不同物理核 ID 数组，可不连续）。例如核号 0 和 3 写为 `[0, 3]`。与采集记录独立核对，不能仅抄回采样结果。`KernelInfo.name` 还须与目标 `implementation.kernel_name` 一致。保留原始 summary 的哈希。
- `kernel_db.cores` 按物理核列出 AIC、AIV0、AIV1 的首末 tick、跨度与窗口占比。`observed_window.instruction_rows` 统计实际入库行，可能受采样影响。跨度包含空隙，不能作为流水忙周期。仅有 summary 时省略 DB 参数和 manifest 中的 `kernel_db`。

## summary 的单位与边界

下例摘自上游两核合成测试的 prof_demo 输出，省略了流水明细。

~~~json
{
  "kernel_info": {
    "kernel_total_clocks": 99,
    "frequency_ghz": 1.65,
    "ai_core_active": 2,
    "kernel_instructions_executed": 20
  },
  "pipe_utilization": {
    "pipeline_util_summary": {}
  }
}
~~~

导入时只采用：

~~~text
duration_s = kernel_total_clocks / (frequency_ghz * 1e9)
duration_us = kernel_total_clocks / (frequency_ghz * 1e3)
~~~

`kernel_total_clocks` 是官方 `sim.KernelInfo.exec_time_ticks` 的转出值，导入器不以各核或指令时长重算它。它表示该 launch 的设备 kernel 窗口，已包含内部流水重叠；不乘活跃核数、不累加 MTE/VECTOR/CUBE 时长。示例的 99 clocks / 1.65 GHz 对应 0.06 μs，不是实测时延。

`diagnostics` 保留原始流水、重叠、带宽、Scalar、Vector、Cache 和 VF 指标。`chip_diagnostics` 给出逐流水样本数、估算平均忙周期、利用率极差以及按该版本换算的每核路径 B/s。[核内流水与带宽口径](npusim-v100.md#从报告定位差异) 说明哪些值可以横向比较。

指令文件为 Chrome Trace JSON，可能分片或 gzip，见 `core_*/trace_core*.json`。单核报告的 `ts/dur` 以微秒编码，`displayTimeUnit: ns` 仅控制显示。[BiProf](https://gitcode.com/cann/npu-simulator/blob/540f1ade80bdaa20d4b88eeb3916bb20a4271bc1/npusim/prof/src/common/utils.py) 默认按架构频率换算，[prof_demo](https://gitcode.com/cann/npu-simulator/blob/540f1ade80bdaa20d4b88eeb3916bb20a4271bc1/npusim/prof_demo/utils.py) 默认用 DB 频率，兼容模式还可能按 1 tick = 1 ns 处理。比较前核对选项，不能用图上跨度替换 kernel 窗口。

summary 不包含本入口要求的 shape、dtype、实现哈希、CA/PV、正确性等身份字段，因此须另附 manifest。上游 `.npu-rep` 包中的 CSV 是 DB 表导出。不要将其或 msprof 的 `OPPROF_*/simulator` 文件套作 NPUSim summary。

## 实现身份与 manifest

在每个 `hardware.kernel_traces.*[].operations[]` 中提供可选的 `implementation` 对象；普通 trace 可省略，NPUSim 绑定必须提供下列字段：

| 字段 | 内容 |
|---|---|
| `op_type`, `kernel_name`, `tiling_key` | 非空字符串，来自实际编译与调用；tiling key 即使为数字也用字符串 |
| `binary_sha256` | 编译后设备 kernel 的小写 64 位 SHA-256，不能填源码或 summary 哈希 |
| `block_dim` | 正整数，实际 launch 参数；不直接等同 `ai_core_active` |
| `inputs`, `outputs` | 非空数组；每项含 `shape`（正整数数组，标量用 `[]`）、`dtype`、`format` |

可附实际 `tiling_data`、stride、编译标志等 JSON 字段，整份 implementation 参与精确匹配。不要省略会改变执行路径的布局/尾块信息。导入器校验身份字段并与配置匹配，但不重算设备二进制哈希、不反向验证 tensor shape 对应的 FLOPs，也不执行 golden；这些证据由采集者提供。

manifest 完整字段如下。先用下方 `--list` 获取 `events` 中的完整目标对象，原样放入 `target`：

| 字段 | 要求 |
|---|---|
| `schema_version` | `"1.0"`，可省略 |
| `mode` | `"ca"`，拒绝 PV，包括命令中的 `--pv` 和 `--sim_mode pv` |
| `correctness` | `"passed"`，有对应精度比对证据 |
| `capture_scope` | `"all_active_cores"`，有完整采集证据 |
| `expected_active_cores` | 正整数，必须等于 summary 的 `ai_core_active` 原值，不用物理核数替换 |
| `kernel_db` | 与 `--kernel-db` 同时提供或同时省略，见[数据库配对](#配对单次-launch-的数据库) |
| `hardware_name` | 精确等于场景的 `hardware.name` |
| `simulator_version`, `simulator_revision` | 本次采集实际版本/修订，非空字符串 |
| `command` | 本次采集完整命令，非空字符串 |
| `summary_sha256` | 输入 summary 原始字节的小写 SHA-256；编辑空白也需更新 |
| `calibration_context` | 完整运行环境，精确等于场景中的同名硬件字段 |
| `target` | `--list` 中选中事件的完整对象，不能只填 event ID |
| `evidence_kind` | `"simulator"`（默认）或 `"synthetic"` |
| `startup_s` | 可省略/null：保留原启动成本；非负数：替换完整启动成本，需独立依据 |
| `source` | `{status, description, uri?, revision?}`；不能使用 `measured` |

`calibration_context` 必须包含非空字符串：`device_sku`、`cann_version`、`hccl_version`、`driver_version`、`runtime`、`runtime_version`、`transport`、`mode`、`timer_boundary`。其中 `timer_boundary` 固定为 `device_only`。不适用的组件记录具体事实，例如未安装驱动且使用 camodel、未调用 HCCL；不能拿 `unknown`/`n/a` 冒充已知环境。保持 profile 与场景一致，不能为命中校准而改写真实环境。

`target` 包含 `event_id/kernel/phase/dtype/flops/memory_bytes/original_startup_s/metadata_match`。`metadata_match` 绑定组件、layer、结构签名、tokens、workload shape、TP/EP/SP、trace ID、原 kernel、operation index、可选 matmul 维度与 implementation；以 `--list` 实际输出为准。同 FLOPs 或算子名不足以复用报告。

## 本项目入口与 synthetic 复现

从项目根目录执行。示例是人为构造的接口验证数据，不要求安装 CANN，不能据此声称得到 Ascend 实测/仿真性能提升。

~~~powershell
# 列出已经展开且有 implementation 的可绑定子算子
python skills/supernode-modeling/scripts/build_npu_sim_calibration.py examples/npu_sim/synthetic.config.json --list
# 只解析报告和时间单位，不生成校准
python skills/supernode-modeling/scripts/build_npu_sim_calibration.py --analyze --summary examples/npu_sim/summary.synthetic.json
# 校验 manifest 并生成可叠加的 kernel_profiles 片段
python skills/supernode-modeling/scripts/build_npu_sim_calibration.py examples/npu_sim/synthetic.config.json --summary examples/npu_sim/summary.synthetic.json --manifest examples/npu_sim/manifest.synthetic.json -o outputs/npu-sim/calibration.json
# 完整运行基线与导入后模型，保存配置、结果和对比
python skills/supernode-modeling/scripts/evaluate_npu_sim.py --output outputs/npu-sim
~~~

`--list` 默认最多 20 条，可用 `--limit` 调整，检查 `total_matching_events/truncated`。`--analyze -o <报告>` 可保存归一化结果。导入默认同时写出 `outputs/npu-sim/calibration.report.json`，也可用 `--report-output` 指定。输出是校准片段；将其与已有条目合并或通过场景顶层 `calibration` 引用，路径按场景所在目录解析，再运行 `validate` 与 `simulate`。重复/冲突的 profile 不会按列表顺序静默取一个。

只有已展开、有实现身份、具备结构和 workload shape、仅占用本地 compute/HBM 与 compute stream 的子算子可导入。未拆分组件、缺少 implementation、collective、megakernel，以及带额外资源或依赖下界的 tile / David 子算子不会进入 `--list`。比较解析流水与 CA 时从同一个父事件分别建模，保留两份配置。不要为了命中而删去原场景的约束。

## 算子内部流水与外层执行

外层仍按声明的子算子顺序执行。NPUSim kernel 时间作为子算子的独占服务时间约束，原 FLOPs、HBM 访问量、资源争用、workspace 与依赖继续生效，不将工作量清零。无争用时不能比导入 kernel 窗口更短；外部 HBM/计算争用可能延长完成时间。不要把内部 MTE2/MTE3 再添加成外层串行事件，否则会重复计算已含在 kernel 窗口中的搬运与重叠。片上路径带宽、工作集和流水占用率不能直接换成 HBM 字节或缓存容量。

官方 AddExample 展示了 shape 和 tiling 身份的重要性：host tiling 先根据 AIV 核数做 ceil 分块，再按 UB 容量为两个输入和一个输出的双缓冲预留六块空间并对齐，最后设置 blockDim 和 dtype 对应 tiling key。device 端裁剪尾核/尾 tile，用两深度队列组织 CopyIn → Compute → CopyOut。源码调用顺序不证明 DMA 与计算完全串行，队列及同步允许内部流水重叠，应以 CA 窗口和 trace 诊断确认。

检查导入报告的 target、provenance、startup policy 和匹配数，再查看完整运行中 `model_metadata.kernel_calibration` 的覆盖率与 evidence kind。仅将同形状、同实现、同环境报告用于当前子算子；prefill/decode、训练 forward/dgrad/wgrad/recompute 分开。性能改善结论仍需未参与校准的同条件验证；synthetic 用例只证明导入、单位与调度语义。

## 固定来源

当前依据为 CANN npu-simulator [0.8.0](https://gitcode.com/cann/npu-simulator/blob/540f1ade80bdaa20d4b88eeb3916bb20a4271bc1/npusim/version.py) 的 2026-12-18 提交 `540f1ade80bdaa20d4b88eeb3916bb20a4271bc1`。核读了 [README](https://gitcode.com/cann/npu-simulator/blob/540f1ade80bdaa20d4b88eeb3916bb20a4271bc1/README.md)、[CLI](https://gitcode.com/cann/npu-simulator/blob/540f1ade80bdaa20d4b88eeb3916bb20a4271bc1/npusim/main.py)、[采集与输出目录](https://gitcode.com/cann/npu-simulator/blob/540f1ade80bdaa20d4b88eeb3916bb20a4271bc1/docs/zh/user_guide/01_user_guide.md)、[默认后端](https://gitcode.com/cann/npu-simulator/blob/540f1ade80bdaa20d4b88eeb3916bb20a4271bc1/npusim/prof/src/frontend/summary_reporter.py)、[回退后端](https://gitcode.com/cann/npu-simulator/blob/540f1ade80bdaa20d4b88eeb3916bb20a4271bc1/npusim/prof_demo/reports/summary.py)、[SQLite 契约](https://gitcode.com/cann/npu-simulator/blob/540f1ade80bdaa20d4b88eeb3916bb20a4271bc1/npusim/prof_demo/database.py) 和[两核合成测试](https://gitcode.com/cann/npu-simulator/blob/540f1ade80bdaa20d4b88eeb3916bb20a4271bc1/tests/test_core/test_prof_demo.py)。实际采集版本由 manifest 记录。

以下为 2026-11-02 核读的历史来源，用于核对旧版命令和 AddExample：

- ops-math `c47568d3b5d22b1570bfbaad40dc63681ff5ca30`：[用户指定的 NPUSim 文档](https://gitcode.com/cann/ops-math/blob/c47568d3b5d22b1570bfbaad40dc63681ff5ca30/docs/zh/debug/npu_sim.md)、[构建/安装/执行脚本](https://gitcode.com/cann/ops-math/blob/c47568d3b5d22b1570bfbaad40dc63681ff5ca30/scripts/ci/run_cannsim_example.sh)、[AddExample tiling](https://gitcode.com/cann/ops-math/blob/c47568d3b5d22b1570bfbaad40dc63681ff5ca30/examples/add_example/op_host/add_example_tiling.cpp)、[AddExample kernel](https://gitcode.com/cann/ops-math/blob/c47568d3b5d22b1570bfbaad40dc63681ff5ca30/examples/add_example/op_kernel/add_example.h)。
- npu-simulator `8dc64db200f497c55db31d3f970e4cc054786a25`：[架构支持](https://gitcode.com/cann/npu-simulator/blob/8dc64db200f497c55db31d3f970e4cc054786a25/README.md)、[使用指南](https://gitcode.com/cann/npu-simulator/blob/8dc64db200f497c55db31d3f970e4cc054786a25/docs/zh/user_guide/01_user_guide.md)、[CLI 与 CA/PV](https://gitcode.com/cann/npu-simulator/blob/8dc64db200f497c55db31d3f970e4cc054786a25/npusim/main.py)、[summary 聚合](https://gitcode.com/cann/npu-simulator/blob/8dc64db200f497c55db31d3f970e4cc054786a25/npusim/prof_demo/reports/summary.py)、[DB 核范围](https://gitcode.com/cann/npu-simulator/blob/8dc64db200f497c55db31d3f970e4cc054786a25/npusim/prof_demo/database.py)、[时钟单位](https://gitcode.com/cann/npu-simulator/blob/8dc64db200f497c55db31d3f970e4cc054786a25/npusim/prof_demo/utils.py)、[两核 fixture 与采样测试](https://gitcode.com/cann/npu-simulator/blob/8dc64db200f497c55db31d3f970e4cc054786a25/tests/test_core/test_prof_demo.py)。

关键内容 SHA-256：NPUSim `summary.py` 为 `ae5fcad32e64b8f3a3e3d4b754d55a5054e1d51b32f74b2fa6181d68762c3537`；ops-math `npu_sim.md` 为 `f5c5178be56854f3aee1f6cfbae9cd2de39ab5d8e6401ed4f707b63e4f20146d`。这些是参考源码哈希，不可填作 manifest 的 summary/binary 哈希。

<!-- provenance: supernode-modeling/v1/9ddcead132f352e0aeda8e0989b0c9c4 -->
