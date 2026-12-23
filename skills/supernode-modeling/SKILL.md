---
name: supernode-modeling
description: Model supernode training and inference with supernode_sim and its editable dashboard. Use for training trace calibration, HCCL concurrency, shared link and HBM contention, SU/SO topology, packet-level communication, PFC/ECN, Flit/Credit, chip microarchitecture, GEMM tiling, cache and bank conflicts, operator traces, resource sizing, TTFT/TPOT (TPOP), latency-driven TP/SP/EP and minimum-SU searches. Covers Ascend 950, CANN NPUSim/cannsim reports, AIC/AIV pipelines, L0–L4 training projections for 10T/20T MoE on 100k–200k cards, Kimi K3, weak scaling, HSDP, pretraining fault recovery and Effective MFU, SFT, DPO, PPO/GRPO, megakernel, prefill/decode disaggregation, DSpark, CSA/HCA/KDA, quantization, checkpoint/offload and Adam/Muon.
---

# 超节点资源与通信建模

用 `supernode_sim` 回答训练或推理要多少卡、哪些张量占用显存、哪些通信拖慢执行，以及哪些布局能满足服务目标（SLO）。输入是用户的模型、硬件、拓扑、负载和并行策略，交付物是可重跑的配置与引擎结果。

实际建模默认先打开可编辑网页。用户指定纯 CLI，或环境无法启动服务时，直接用命令行完成数值工作并说明网页状态。仅维护 skill、参考资料或引擎代码时跳过网页启动。只设计互联拓扑时，直接使用[拓扑子 skill](subskills/supernode-topology/SKILL.md)，无需模型或负载。

[运行示例](#从配置跑一次仿真) · [仿真粒度](#选择通信与计算粒度) · [按问题选命令](#按问题选择资料和命令) · [解读结果](#解释结果时的关键口径) · [校准方法](#按数据来源选择校准方法)

## 从配置跑一次仿真

### 找到可运行环境

引擎由仓库或已安装的 `supernode_sim` 包提供。按用户指定路径、`SUPERNODE_SIM_ROOT`、当前目录及其父目录的顺序查找仓库。根目录含 `supernode_sim/` 和 `pyproject.toml`。仓库自带的 skill 位于 `skills/supernode-modeling/`。

下文从仓库根目录运行，`python` 指项目的 Python 3.11+ 解释器。Windows 有项目虚拟环境时，可将 `python` 换成 `.\.venv\Scripts\python.exe`。用 `python -m supernode_sim --help` 确认入口。仅安装了包时可直接传入自己的场景，随仓示例需要仓库路径。缺少模块或文件时报告具体依赖或路径。

### 调用时自动准备前端

实际建模默认运行 skill 自带的启动器。若 skill 已复制到其他位置，使用脚本实际路径。有仓库时传入仓库根目录，仅使用安装包时省略 `--project-root`。

```powershell
python skills/supernode-modeling/scripts/launch_frontend.py --project-root .
```

- 启动器校验页面资源并返回 JSON。`status` 为 `started` 或 `reused` 时，用本任务的标签页或新标签页打开返回的 `inputs_url`。缺少浏览器工具时提供实际 URL 并说明服务状态。启动失败时按返回的原因和日志修复，保留其他服务与未提交的草稿。
- 将本次完整配置载入输入页。用户只想查看或编辑时停在这里。已请求运行时，`estimate`、`simulate` 和 `serve` 可用网页 API 校验、提交并在历史中查看。服务任务同时保存模型和请求快照，历史输入先复制再编辑。其他分析走各自的 CLI 或 API。交付后保留服务供用户复跑。[网页启动、输入同步与故障处理](references/frontend.md)

### 校验场景并运行

优先使用已有配置，在工作目录保存可重跑的场景。`sources` 记录字段来源，`assumptions` 记录假设。模型结构未公开时，明确标注采用的合成（synthetic）结构。只询问现有资料无法补齐且会改变结论的字段。原生场景先校验再运行，独立研究清单用对应命令解析。[配置字段、单位与 CLI](references/configuration.md)

走 CLI 时可用下面的合成推理场景跑通一次。它有两条不同长度的请求。第一条命令返回 `valid` 后，再运行第二条。网页中已提交的任务用原任务 ID 查看结果。

```powershell
python -m supernode_sim validate examples/demo_inference.yaml
python -m supernode_sim simulate examples/demo_inference.yaml -o outputs/demo-inference
```

打开 `outputs/demo-inference/report.md` 看结论。同目录的 `result.json` 中，`metrics.latency_breakdown.ttft.sequence` 标出哪条请求决定了批次的首 token 时延。`config.resolved.json` 可直接用于复跑。

## 选择通信与计算粒度

大规模筛选沿用默认流体通信和算子 roofline。需要解释具体瓶颈时，保留同一模型、并行组、物理放置和负载作为对照，按问题选择可独立启用的细化项。

- **通信包级仿真（packet level）**。研究分包、短尾包、汇聚排队或逐跳流水时配置 `hardware.packet_simulation`。先用 `estimate.packet_plan` 核对规模，再用普通 `simulate` 查看 `packet_hops.csv`、链路积压和最后一包交付时刻。区分端点 payload、含头逐跳字节和关键路径时间。[包级调度与校验](references/packet-simulation.md)
- **硬件微架构**。从编译实现确认 GEMM 的 M/N/K、tile、核数、时钟和搬运路径。用 `build_tile_pipeline.py` 检查片上容量、尾块、单双缓冲和流水依赖，再绑定到匹配的父算子。其他算子按实际实现用子算子 trace、微基准或 NPUSim 校准。[分块流水与双卡联合示例](references/tile-pipeline.md)
- **Ascend 950 芯片仿真**。缺少运行报告时，可用 [NPUSim v100 参数与 BF16 算例](references/npusim-v100.md) 做敏感性分析。已有报告时分开检查物理核、AIC/AIV 子核、流水忙时与重叠率。分析器常量仅用于明确标注的假设，不能据此改写目标 SKU 的峰值或时钟。
- **联合分析**。分别运行基线、仅分包、仅细化计算和两项同时开启的场景。对比步时或 TTFT/TPOT、命中范围、瓶颈链路和关键路径。两项可能经 HBM 争用或依赖相互影响，最终时延取联合调度结果。合成输入只验证机制，误差用同条件留出数据评估。

## 按问题选择资料和命令

下表的命令均接在 `python -m supernode_sim` 后。先按用户要回答的问题选一行，再读对应资料。

| 问题 | 入口与输入 | 如何判断结果 |
| --- | --- | --- |
| 配置能否解析？带宽和耗时的必要下界是多少？ | `schema` 查字段，`validate` 校验完整场景，`estimate` 做估算 | 核对容量、带宽和假设。SLO 是否满足需要实际调度结果。[配置与状态](references/configuration.md#cli) |
| 一个训练步要多久？checkpoint、FSDP2、Adam/Muon 或 offload 有何影响？ | `simulate` 加训练场景。预训练、继续预训练、SFT、DPO、PPO/GRPO 先选择任务类型 | 看步时、MFU、HBM 和任务阶段。[训练任务与示例](references/training-tasks.md) · [训练执行策略](references/training.md) |
| 固定一批请求，首 token 和后续 token 各要等多久？ | `simulate` 加推理场景，填写每条请求的输入和输出长度 | 看模型执行的 TTFT（首 token 时延）和 TPOT（首 token 后的平均间隔，别名 TPOP），按需检查 KV、offload 和 Engram。[固定 batch 推理](references/inference.md) · [计时边界](references/runtime-calibration.md#指标定义) |
| 请求先后到达，排队后有多少能满足 SLO？ | `serve` 加模型场景和 `--serving` 请求调度文件，`serving-schema` 查其字段 | 客户端 TTFT 从到达算起。查看排队时间、达标吞吐（goodput）和样本分位数。当前使用隔离实例、先到先服务（FCFS）、固定成批。[服务仿真](references/serving.md) · [ServingCast 支持范围](references/msmodeling-servingcast.md) |
| 对比一组精度或布局，或找可行的最小 SU | `sweep` 加 `--axes` 扫描组合，`size-su` 按单域或多域搜索 | 报告已检查的候选、调度策略和失败原因。显式图改变卡数、SU 大小或域成员时，逐候选重建并校验。[扫描示例](references/configuration.md#cli) · [最小 SU 与路径](references/topology.md) |
| 已知 TTFT/TPOT 目标，如何选 TP/SP/EP、输入长度与 Decode batch？ | `feedback` 固定模型、硬件和拓扑，在每个候选上联合执行 Prefill 和 Decode | 在满足时延与资源约束的已检查候选中选 Decode 吞吐最高者。SP 共用 TP rank，推荐值取自同一候选的长度和 batch。[反向搜索与复跑](references/feedback.md) |

### 训练扩展与故障恢复

对 10T/20T MoE、10 万/20 万卡的多级训练仿真，优先用 [`training-fidelity` 分级推算](references/training-fidelity.md)。L0 看资源下界，L1 看依赖与通信暴露，L2 看分块与分包，L3 看缓存、Bank 冲突与 PFC/ECN，L4 看微操作、HBM 行访问、跨 Die、Flit/Credit 和可选能耗。独立清单走 CLI，调用 `scripts/benchmark_training_fidelity.py` 验证主机开销。明确区分全步推算与局部采样，需要逐卡轨迹时另选代表性小图。

Ascend 多机训练用 `training-fidelity` 的 `--ascend-profile examples/npu_sim/ascend-v100.yaml` 或清单内 `ascend`，保留无该选项的基线。L1–L4 可按阶段和调用数接入本地 FP8 GEMM 的 NPUSim CA 窗口。用 `ascend_pipelines.csv`、暴露通信和整步时延一起解释变化。[五级接入与校准范围](references/training-fidelity.md#ascend-多机训练)

已有 GEMM 形状、精度、FlashAttention 分段或分组专家行数时，用[训练算子与整步反馈](references/training-operators.md)选择 `operator_model`。多通道环序、卡间到达差和端口信用用 [L4 多卡回放](references/l4-replay.md)。先对照逐包结果，按同组、同载荷的覆盖量回填并重新调度，保留原始预测。

需要分级单步算子占比或 Chrome/Perfetto Trace 时，交付 `timeline.json` 或 `traces/*.trace.json`、`operator_trace.html` 和 `operator_breakdown.csv`。L0 按限制资源解释下界，L1–L4 按计算与暴露通信解释整步。单独标明子算子估算及其分摊依据。[单步算子 Trace](references/training-fidelity.md#单步算子-trace)

分析计算、通信和 Overlap 时，优先看 `training.activity` 轨道与 `step_activity.csv`，按“仅计算 + 仅通信 + 重叠”核对步时。L1–L4 用 `training.overlap` 检查参与重叠的算子配对，L0 只报完全重叠假设。同一段重叠已计入计算总量和通信总量，不重复相加。

多流 HCCL 争用或训练实测拟合见[训练 Trace 对照与校准](references/training-fit.md)。已有逐流依赖图或归一化的单卡单步轨迹时，用 `scripts/evaluate_training_contention.py` 区分通信窗口重叠、同路径传输与带宽饱和。分级汇总轨道不能恢复真实流序。分别核对步时、暴露通信和关键配对，保留未校准结果、上一轮实测基线及独立验证范围。

| 研究问题 | 运行与交付 |
| --- | --- |
| 单个超节点扩到多个，训练效率如何变化？ | `training-scaling` 从同一份已解析模型、硬件速率和软件配置出发。强扩展固定全局每步 token，弱扩展固定每卡每步 token。分列每卡发送量、每卡暴露通信、步关键路径通信和峰值 HBM。留出实测只用于评分。[跨规模训练验证](references/training.md#跨规模训练验证) |
| 10T MoE 扩到十万至二十万卡，每卡 2K/4K 如何选 CP 和 HSDP？ | `training-weak-study` 用数据集完整序列长度和每卡本地长度推导 CP、全局 batch 和每步 token。按实际参训卡数算线性度，以 Effective MFU（健康 MFU × TTR）选布局。未绑定数据集时先生成计划，已绑定时交付 `report.html`、候选数据和 `reproduce.py`。[昇腾弱扩展研究](references/training-weak-study.md) |
| 故障会影响哪些 rank、哪些更新，如何恢复？ | 从物理故障、通信与状态传播、可信进度三个范围选路。原生 `simulate` 可对慢卡和受损链路重算步时；已有步时用 `training-reliability` 重放。按根因选 Step 重试、进程换备、全组恢复或静默损坏后的可信回滚。[故障分类与恢复条件](references/training-faults.md) · [配置和计时](references/training-reliability.md) |
| 恢复慢在控制面还是数据面，优化哪一项更有效？ | 逐次列出控制面、数据面、重叠和恢复总时延，另报作业全停与首次提交。按步研究用 `training_reliability_planes.yaml` 固定轨迹分别缩短两面耗时。算子级用实际续传、重归约、加载或补算的完成时刻核对。[计时边界、论文依据与对照实验](references/recovery-latency.md) |
| 卡数增长、批量掉卡或建组并发会让控制面多等多久？ | 用 `faults.<名称>.heartbeat` 和 `policy.control_plane` 建模。核对告警排队、屏障等待、成员确认、启动批数与受影响的通信组。原生训练按实际组成员，独立规模研究按指定组族。[四卡及十万卡控制面算例与校准](references/control-plane.md) |
| 链路故障时重传多少，改道能否缩短步时？ | 在原生预训练启用 `operator_recovery`，对指定物理边配置 `reroute`，查看主路中断、备路续传、重复发送和逐跳流量。[配置与对照](references/training-reliability.md#集合通信分块重传与改道) |
| 梯度归约失败时能否只重试一个桶？ | 原生预训练的 `tiered` 策略用 `gradient_bucket_retry` 模拟成员和快照都存活的瞬态故障。对比健康步的快照成本、局部重试的净增量与整步回退。[双层四卡示例与计量](references/training-reliability.md#dp-梯度桶局部重试) |
| HSDP 掉卡后谁有相同分片，能否让同一专家的副本接手？ | `replica_restart` 按稠密、专家两类状态选同代来源。独立 MoE 网格可加 `expert_replay` 和 `expert_layers`，比较镜像后局部补算与无镜像整步重跑的工期。[副本迁移和专家补算](references/training-reliability.md#hsdp-副本迁移与-moe-专家分区补算) |
| 一个 HSDP 域离线后，谁能提交模型更新，global batch 怎么变？ | 在同一布局和轨迹上比较原 DP 成员等待、健康域重分配 microbatch 保持 batch、健康域按缩小的 batch 更新。记录每步有效 token、最忙域轮数、首次提交、恢复满吞吐及相同 token 预算的工期。[三种策略与 12 域算例](references/training-reliability.md#hsdp-域隔离与外层-dp-更新) |

## 哪些输入会改变结论

### 拓扑作为输入

- **并行与拓扑。** Attention 与 MoE 共池时，每个流水段内 `tp × cp × attention_dp = expert_tp × ep × expert_dp`。核对实际 TP/CP/EP 成员与每卡 KV、专家权重和路由负载。CP＋EP＋FSDP 可设 `pp=1`，用 `execution.fsdp_domain` 分别核算稠密和专家分片组，以及 reduce-scatter 后的副本同步。[并行组与旧配置](references/configuration.md#attention-和专家并行组) · [无流水线训练示例](references/training.md#无流水线的-cpep-与-fsdp-训练)
- **SU/SO 路径。** 原生 `hardware` 可直接使用，独立拓扑规范先用 `build_topology.py` 编译。scale-up（SU）域大小按卡计，scale-out（SO）域成员按 SU 计。结合主机、物理 rank、有向链路和共享带宽，核对同 SU、跨 SU 同 SO 域、跨 SO 域的实际路径。保留来源、规范与编译结果。卡数与并行布局冲突时报告冲突，保留用户的 DP 和全局 batch。[拓扑输入契约](references/topology.md)

### 训练任务的执行与核对

新分类任务用 `workload.training` 或 `features.training_task`，需要显式 `model.architecture`。省略任务字段时沿用原训练路径。SFT 分开处理、有效与监督 token，DPO 的 batch 计偏好对，RL 分开 rollout、评分和 actor/critic 更新。PPO/GRPO 当前为共池串行、PP=FSDP=1，一个 step 是完整迭代。[任务参数、阶段与五类复跑示例](references/training-tasks.md)

### 加速特性与分阶段执行

- **加速特性。** 先用 `list-features` 查支持范围，再用顶层 `features` 或 `--features` 配置，以 `model_metadata.feature_plan` 核对生效项和建模方式。保留重复设置的冲突检查。CSA/HCA/KDA 要按逐层结构和维度建模，模型质量另需验证。DSpark 要给 draft 成本、驻留和接受数。Megakernel 要给有序组与融合启动成本，并查实际匹配、跳过原因和成员 profile。仅在有匹配时计算融合收益。[特性输入与组合限制](references/features.md)
- **Prefill / Decode 分离。** 普通 PD 交接要求两池布局相同，DP=PP=1。总卡数为单池的两倍，两池分别驻留权重，状态和首 token ID 沿实际拓扑传输。TTFT 截止 P 池首 token，交接影响首个 Decode 间隔。DeepInfer 常比较 P 小 EP、bs=1 与 D 宽 EP、bs=128/256。布局或 batch 不同时分阶段运行，注明 batch 按 Attention 副本还是整个池计。[PD 交接](references/features.md) · [DeepInfer 阶段选型与官方基线](references/deepinfer.md)

## 解释结果时的关键口径

交付配置、来源与版本、复跑命令、实际输出路径，以及结论成立的条件。区分缺参、执行失败、资源不可行和已执行但 SLO 未达标。保留失败候选及原因，估算、未完成或未定义的时延与占比标为不可用。

| 要解释的量 | 从哪里取数，怎样读 |
| --- | --- |
| 训练步时、通信暴露和空泡 | 原生逐事件训练完成后交付 `training_summary.json` 和 `training_breakdown.svg`。平均步时看关键路径，通信暴露和空泡看同卡活动区间并集。主要计算算子、暴露通信算子各以所属时段为分母。分类训练另看 `metrics.training_task` 与 `training_task_stages.csv` 的 token、优化步和阶段时间。[训练结果解释](references/training.md#结果解释) |
| TTFT / TPOT 总时延和组成 | 从 `metrics.latency_breakdown` 与 `latency_breakdown.csv` 取各指标对应请求的关键路径。计算、节点内 / SU / SO / 其他通信、同步、调度、内存等待与资源争用沿该路径归因。单输出 token 的 TPOT 留空。搜索保留每个候选的记录，展示推荐候选的拆解。[时延分项](references/latency-breakdown.md) |
| 哪个算子耗时最多 | 交付 `operator_breakdown.csv` 的完整排行。推理按 TTFT、TPOT 窗口，训练按 `metrics.training_latency_breakdown` 的平均步、首步与可用的稳态步。算子占比除以窗口时长，算子内计算、通信、访存、启动等占比除以算子时长。重叠服务按限制资源归因，缺少内部证据时保留未细分项。[算子表与分母](references/latency-breakdown.md#最终报告的算子表) |
| HBM、主机内存与通信量 | 分清总参数、每 token 活跃参数和中间激活。按组件 × 状态列出逐层、逐设备数据，分别核算复制、分片和生命周期，取同一时刻的峰值构成。权重驻留和回传精度分别配置，主机 DRAM/DDR 按同一池计容。通信分端点 payload 与逐跳物理字节，dispatch/combine 是 all-to-all-v 的用途分类。[组件、Adam/Muon 与 K3 存储明细](references/memory-breakdown.md) · [通信账本](references/topology.md#collective-与字节记账) |

## 按数据来源选择校准方法

| 手头的数据或问题 | 执行与核对 |
| --- | --- |
| 真实推理比仿真快或慢 | 对齐计时边界、负载、精度、软件路径、SKU 和拓扑。分 Prefill/Decode 调整 kernel、collective 服务时间和启动开销，核对匹配覆盖，交付拟合前后结果。误差用同条件的独立留出实测计算，缺少实测时报告预测及限制。[运行时校准](references/runtime-calibration.md) · [执行模型拟合](references/runtime-fitting.md) |
| 公开推理 benchmark | 用 `compare_inference_benchmarks.py` 核对配置和指标，按 `evidence_kind` 区分硬件实测与作者估算。[公开基准比较](references/public-benchmark-validation.md) |
| Kimi K3 / Ascend 950 | 按来源区分模型结构、硬件规格、运行假设。引用 950DT 的 10 ms 数据时核对投机、batch 和计时边界。[配置样例](references/ascend950-kimi-k3.md) · [运行时证据](references/kimi-k3-runtime-evidence.md) |
| 训练 MFU、Marin 或湛卢日志 | 对齐每步 token、参训卡数、dtype 峰值和模型前反向 FLOPs 分子。用 `metrics.training_accounting` 分列重算、optimizer 和辅助工作。对比固定容量与 ragged EP 时报告发送行、有效专家计算和填充。[Marin 校准](references/training.md#marin-训练校准) · [湛卢 / TorchTitan 口径](references/zhanlu-training.md) |
| NIC/PCIe 亲和性、多 spine 或 A3 HiAM/HCCS | 用物理设备映射 `io_groups`，分别核对单卡注入、主机聚合和共享上联。改变接线、路由或 rank 后核对 profile 的拓扑签名。[硬件拓扑拟合](references/hardware-topology-fitting.md) |
| HCCL/msprof 数据或新 Ascend 环境 | 用 `build_runtime_calibration.py` 分环境建模，在同条件已测 payload 区间内插值。报告精确匹配、插值和未覆盖范围。[多环境适配](references/ascend-runtime-adaptation.md) · [实测采集](references/ascend-measurement-sources.md) |
| 算子 trace 或其他训练 / 推理仿真器 | 用 `hardware.kernel_traces` 按阶段、矩阵维度和逐请求长度展开子算子，按匹配的 profile 校准。[参考仿真器映射](references/reference-simulators.md) · [子算子执行描述](references/operator-traces.md) |
| DavidV100 MicroBenchmark | 在有测量依据的子算子填 `resource_demands` 与 `dependency_floor_s`。先合并同一物理资源的需求，对独立资源取最大值，保留 HBM 争用。结论限定于对应芯片和测试条件。[DavidV100 微架构](references/david-v100-microarchitecture.md) |
| NPUSim/cannsim 算子报告 | 先用 `build_npu_sim_calibration.py --analyze --summary` 检查单次 launch。缺频率时用 `--kernel-db` 核对同次记录。只将通过正确性、覆盖与实现身份核验的 CA 窗口绑定到子算子。PV 仅用于功能验证。[报告、DB 与校准](references/npu-simulator.md) · [流水与瓶颈诊断](references/npusim-v100.md#从报告定位差异) |

## 大型仿真与断点恢复

大型结构化推理且 DP=PP=1，只需性能、流量和容量峰值时优先流式运行。需要包级通信、完整生命周期、训练、megakernel 或 PD 时使用普通引擎。批量搜索按主机内存选择 `--workers`，在相同场景下比较主机耗时和数值。[流式推理](references/inference.md#大规模结构化推理)

读取大型结果前查 `artifact_export` 的实际文件名。`estimate` 和 `simulate` 都可用 `--full-detail` 导出该模式的全部明细，实际事件时间线取自 `simulate`。恢复中断的实验先检查原输出和 `checkpoint/`，匹配已提交的数值轨迹后继续导出。[运行资源、导出与恢复](references/resource-usage.md)
