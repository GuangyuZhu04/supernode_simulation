# L0–L4 分级训练仿真实现方案

[五级总览](README.md) · [特性对照与联合配置](features.md) · [整体架构](../architecture/simulation-architecture.md) · [联合调度与真机验证](#联合调度与真机验证)

## 各级模型与输出字段

`training-fidelity` 估算规则布局的混合专家模型（MoE）训练步时。五级共用一份模型、负载、并行布局和显存准入规则。L0 给出资源下界，L1 建立 MGraph 操作图，L2–L4 用局部仿真得到的服务时间重新调度。默认压缩重复层用于均衡筛选。分析跨卡等待、预取和偏斜时，使用[逐层全局模式](../../skills/supernode-modeling/references/mgraph.md#逐层跨卡预测)。任意一级都能单独运行。

[**L0–L4 特性对照与联合配置**](features.md) 列出各级沿用和替换的机制，提供同一份 YAML 配置、四种 SU/SO 流控组合及结果核对方法。只运行 `--levels L4` 即可同时使用分块流水、缓存、微操作和分域流控。要另取 L0 下界或比较不同级别的步时，可一次指定多级。

| 实现方案 | 适合回答的问题 | 先看 `result.json` 中的哪些字段 |
|---|---|---|
| [L0 整步资源下界](l0.md) | 模型装得下吗？即使完全重叠，哪项资源仍限制步时？ | `hbm_components_bytes`、`resource_bounds_s` |
| [L1 算子与集合通信](l1.md) | CP、EP 和权重预取各掩盖了多少通信？ | `traffic_by_axis`、`overlap_s`、`mgraph.critical_path`、压缩模式的 `phase_graph` |
| [L2 分块计算与多跳分包](l2.md) | GEMM 补齐、单双缓冲、包头和跳数怎样影响服务时间？ | `compute_probes`、`network_probes`、`projected_wire_bytes` |
| [L3 缓存、Bank 冲突与拥塞反馈](l3.md) | 访存复用、片上冲突和 PFC/ECN 如何改变步时？ | `sample_metrics`、各计算样本的 `cache` 和 `vector` |
| [L4 微操作、HBM 行访问与信用流控](l4.md) | 发射、跨 Die、信用窗口限制在哪里？能耗如何估算？ | 计算样本的 `controller`、网络样本的 `control`、可选 `energy` |

## 运行与对照

[示例清单](../../examples/training_fidelity.yaml) · [五级结果报告](../examples/training-fidelity/report.md) · [离线时间线](../examples/training-fidelity/operator_trace.html)

在仓库根目录，使用已安装[项目依赖](../../pyproject.toml)的 Python 3.11+。Windows 可将 `python` 换为 `.\.venv\Scripts\python.exe`。省略 `--levels` 会运行全部五级，指定时按给定顺序执行。

```powershell
python -m supernode_sim training-fidelity examples/training_fidelity.yaml --levels L0 L1 L2 L3 L4 -o outputs/levels
```

示例用 10T、20T 两个标称模型，分别在 100,000 和 200,000 卡上运行五级，共 20 个场景。模型形状和硬件速率均为合成假设。

- **并行组**。上下文并行（CP）将一条序列分给 4 卡。专家并行（EP）将路由专家分布在 32 卡上。全分片数据并行（FSDP）以 4,000 卡为一域，稠密状态按 4,000 卡分片，专家状态按 125 卡分片。外层数据并行（DP）在 25 或 50 个域之间同步梯度。
- **网络域**。每个 Scale-up（SU）域包含 1,000 卡。同一 SU 内的发送量计入 SU，跨 SU 的发送量计入 Scale-out（SO）。通信组可以跨越多个 SU。

下表取 **10T、100,000 卡**，时间单位为秒。L0 的三项时间是理想分解，L1–L4 来自调度区间的交集。三项之和等于步时，表内数值已四舍五入。模型 FLOPs 利用率（MFU）的分子只包含有效前反向计算。

| 级别 | 仅计算 | 仅通信 | 重叠 | 单步 | MFU |
|---|---:|---:|---:|---:|---:|
| L0 | 0.000000 | 12.241954 | 1.918313 | 14.160267 | 6.60% |
| L1 | 0.375412 | 14.661370 | 1.551139 | 16.587920 | 5.64% |
| L2 | 0.607593 | 14.208795 | 2.258695 | 17.075082 | 5.48% |
| L3 | 0.565775 | 18.324874 | 2.377107 | 21.267756 | 4.40% |
| L4 | 0.642125 | 17.930237 | 2.547762 | 21.120125 | 4.43% |

**为什么示例中 L4 比 L3 快了约 0.148 秒？** 清单同时细化了芯片模型，并将 SU 从 PFC/ECN 切到 Flit/Credit。用清单副本将 `network.l4_credit_domains` 设为 `[]`，让 L4 沿用 L3 网络，步时为 21.328030 s，比 L3 长约 0.060 s。再仅给 SU 启用信用流控，步时缩短约 0.208 s。该结果取决于给定的窗口、带宽和协议参数。级别越高，步时未必越长，预测误差也需独立实测验证。

## 从输入到单步时间

```mermaid
flowchart TD
    A["CLI 读取独立清单"] --> B["FidelityStudy 校验布局"]
    B --> C["run_case 按模型、卡数、级别生成场景"]
    C --> D["模型参数、每步负载与每卡容量"]
    D --> E{"HBM 容量足够？"}
    E -->|否| F["保存容量明细和失败原因"]
    E -->|是| G["四类计算工作和七类通信载荷"]
    G -->|L0| H["取各资源总服务时间的最大值"]
    G -->|L1| I["算子 Roofline 与集合通信启动和传输"]
    G -->|L2–L4| J["代表矩阵和平均消息采样，换算服务时间"]
    I --> K["MGraph 调度压缩阶段图或逐层跨卡图，取得步时与关键路径"]
    J --> K
    K --> L["L4 可选能耗与温度估算"]
    K --> M["算子归因与时间构成"]
    L --> M
    H --> M
    M --> N["导出报告、明细和时间线"]
    F --> N
```

1. [`cli.py`](../../supernode_sim/cli.py) 将独立清单交给 [`run_training_fidelity()`](../../supernode_sim/training_fidelity.py)。`FidelityStudy.layout()` 要求 `CP = sequence_length / local_sequence_length` 为正整数。卡数候选不能重复，每项都要能被 `su_size`、`fsdp`、CP 整除。`ep` 须整除 `fsdp` 和每个模型的专家数。`hardware.su_rtt_us` 须包含对应的 SU 大小。
2. [`Model.inventory()`](../../supernode_sim/case_studies/weak_scaling/inputs.py) 通过[张量清单](../../supernode_sim/components.py)统计首层、中间层、尾层，重复的中间层按重数计入。`reported_total`、`reported_active` 只供对照。示例按形状计算约为 9.649T、19.844T。每个候选只需要一个代表卡模板和最多三个层模板。
3. `Bucket.workload()` 使用等长完整序列。`global_batch_size = cards / CP`，`effective_tokens = cards × local_sequence_length`。示例每卡 2,048 token，序列长 8,192，CP 为 4。10 万卡时每步 25,000 条序列，20 万卡时为 50,000 条。这是固定单卡负载的弱扩展。
4. [`healthy()`](../../supernode_sim/case_studies/weak_scaling/performance.py) 先做 [HBM 准入](l0.md)，再按级别计时。L2–L4 的 `_Probes` 调用 [`compute_probe()`](../../supernode_sim/fidelity_compute.py) 和 [`network_probe()`](../../supernode_sim/fidelity_network.py)，更新服务时间。[MGraph 调度器](../../supernode_sim/fidelity_mgraph.py)将这些服务绑定到操作图并计算步时。压缩模式按预算拆分预取和重叠，逐层模式按并行组汇合和服务区间取交集。L4 有能耗配置时才运行 [`project_energy()`](../../supernode_sim/fidelity_energy.py)。
5. [`step_trace()`](../../supernode_sim/fidelity_trace.py) 分解可行场景的步时。`write_fidelity_report()` 与 [`export_traces()`](../../supernode_sim/fidelity_trace_export.py) 写出结果。顶层 `status` 按全部、部分、无场景可行分别为 `complete`、`partial`、`infeasible`。前两种 CLI 返回码均为 0，全部不可行时为 3。布局或采样预算错误会报错，应先修正配置。

## 如何核对结果

| 输出文件 | 核对方法 |
|---|---|
| `report.md`、`cases.csv` | 先按 `model + cards + level` 选行，检查 `status` 和 `reason`。报告步时为毫秒，CSV 的 `_s` 为秒。失败场景不提供步时。 |
| `result.json` | `config` 保存展开默认值后的清单。`cases[]` 保存计算明细。固定模型、卡数和输入时，核对各级 `training_flops_per_step`、`hbm_peak_bytes`、`su_sent_bytes`、`so_sent_bytes` 一致。`hbm_access_bytes` 可随分块和缓存模型变化。 |
| `step_activity.csv`、`step_activity.svg` | 压缩模式核对 `仅计算 + 仅通信 + 重叠 = 步时`。全局模式还需加 `idle_s`。CSV 汇总表 `cases.csv` 的 `overlap_s` 是标量，JSON 场景的 `overlap_s` 在 L1–L4 按 CP、EP、FSDP 分项，五级总重叠均可从 `operator_trace.activity.totals_s.overlap` 读取。 |
| `operator_breakdown.csv`、`operator_breakdown.svg` | 按场景汇总 `granularity=group` 的 `share_pct` 应为 100%。`estimated_part` 是父项内部的比例估计，不能再与父项相加。 |
| `operator_trace.html`、`timeline.json`、`traces/*.trace.json` | HTML 可离线打开。用 Perfetto 或 Chrome 查看汇总或单场景轨道。L0 按限制资源归因，L1–L4 按计算和暴露通信归因，全局模式单列空闲。[轨道与分母说明](../../skills/supernode-modeling/references/training-fidelity.md) |

当前模型假设 TP=PP=1、梯度累积为 1、整层重算、FP8 权重、BF16 激活和梯度、FP32 Adam，路由均衡。每个场景最多评估 3 个代表矩阵和 7 类通信 × 2 个域。`expansion` 记录实际采样量，`projected_packets` 和 `projected_wire_bytes` 是代表卡整步推算量。默认压缩模式在固定预算下无需展开所有卡、层和报文，仿真程序在主机上的耗时见[独立基准](../examples/training-fidelity/benchmark.md)。

要追踪逐卡调度或不规则拓扑，可用原生 `simulate` 运行代表性小图，参见[函数级流程](../architecture/simulation-function-flows.md)。要纳入数据集分桶、故障和恢复，参见[弱扩展研究](../../skills/supernode-modeling/references/training-weak-study.md)。

## 联合调度与真机验证

[异构训练图的跨卡调度](../../skills/supernode-modeling/references/training-operators.md#多流与跨卡训练预测)覆盖 MGraph 信号、FSDP 生命周期、命令队列、MegaMoE 分阶段反向和小矩阵逐波仿真。按[联合调度实验](../../skills/supernode-modeling/references/training-execution.md)组合 [8 卡配置](../../examples/training_dag_precision.yaml)、训练图和[调度清单](../../examples/training_dag_schedule.yaml)。分项模型见[物理网络](physical-fabric.md)、[主机提交](host-execution.md)与[板内资源](board-resources.md)。

| 验证实验 | 对照内容 |
|---|---|
| [盘古 200B-VL 逐算子验证](pangu-200b-accuracy.md)与[盘古分项验证](pangu-schedule-v3.md) | 区分历史单卡活动和训练日志可验证的范围，查看前反向切分、误差变化、退步项和复跑入口。 |
| [8 卡 Ascend 950DT 减层训练实测对照](issue5.md)与[单因素对照](issue5-v2.md) | 复现 Issue #5 的五级步时，分解 AdamW、其他计算和暴露通信的差距，按层数留出验证，并检查速率、缓存采样与专家分块。 |
| [TorchTitan 与第二轮真机验证](issue5-round2.md) | 用双层算例说明分项校准方法，对照 10 组配对实验，分析专家路由、到达偏差、整层重算与校准误差。 |
| [Issue #5 直接仿真与真机差距](issue5-direct.md) | 使用提交 `2cc30db` 先生成预测，再与 9 组 FullAC 训练比较，另列原生重算开关对照。该实验未使用实测时长拟合。 |

## 运行相关测试

在已安装 `test` 可选依赖的环境运行。覆盖参数模板与通信组几何、分级步时、局部计算与网络机制、能耗和时间线导出。

```powershell
python -m pytest -q tests/test_training_fidelity.py tests/test_fidelity_compute.py tests/test_fidelity_network.py tests/test_fidelity_energy.py tests/test_fidelity_trace.py tests/test_scale_algebra.py
```
