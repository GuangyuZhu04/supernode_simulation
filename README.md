# 超节点通信与资源需求建模

[多流训练图联合调度](skills/supernode-modeling/references/training-execution.md)支持等价卡自动划分、跨机柜有向共享端口、分层集合、CPU 和 Runtime 队列、双 die 竞争、路由直方图、激活卸载与连续更新。用 [8 卡示例](examples/training_dag_joint.yaml) 对比 L0–L4，再用[盘古验证说明](docs/training-fidelity/pangu-schedule-v3.md)核对误差和适用范围。

[MGraph 全局时序](skills/supernode-modeling/references/mgraph.md#逐层跨卡预测) 将 L1 的算子、流序、通信组和启动间隙用于 L1–L4 的整步调度。运行 `python -m supernode_sim training-fidelity examples/training_fidelity_operators.yaml --mgraph examples/mgraph_training.yaml --levels L1 L2 L3 L4 -o outputs/mgraph-slow` 查看单卡延迟如何传到其他 rank。用 `mgraph_critical_path.csv` 查阻塞源，`mgraph_events.csv` 查等待与通信主体。只写 `--mgraph` 运行无扰动逐层基线。

[MGraph 训练图回放](skills/supernode-modeling/references/mgraph.md) 用同一份带时长的图对比局部优化前后，分开看启动间隙、集合通信等待和通信主体。运行 `python skills/supernode-modeling/scripts/run_mgraph.py --trace examples/mgraph_window.yaml --edits examples/mgraph_edits.yaml -o outputs/mgraph-demo`，查看 `summary.json`、`critical_path.csv` 和 `timeline.trace.json`。有原始 L4 窗口时可重新调度分包与 HBM 核对收益。

[按形状拟合训练算子并把多卡窗口接回整步](skills/supernode-modeling/references/training-operators.md) 可运行 `python -m supernode_sim training-fidelity examples/training_fidelity_operators.yaml --l4-replay examples/l4_replay_operators.yaml -o outputs/typed-training`。示例按精度和阶段选择 GEMM 参数，单独建模融合注意力、分组专家与辅助算子，并保留替换前的 L4 结果。

[L4 多卡通信离散事件仿真](skills/supernode-modeling/references/l4-replay.md) 可用 `python -m supernode_sim training-fidelity examples/training_fidelity_multirank.yaml --levels L4 --l4-replay examples/l4_replay.yaml -o outputs/l4-demo` 运行。打开 `outputs/l4-demo/l4_replay/replay.html` 查看逐卡依赖、端口排队和信用阻塞。[8 卡单因素对照](docs/examples/l4-replay/report.md) 比较环序、参与者到达、SL、信用和 HBM。未指定回放窗口时，原整步预测路径保持不变。

[分级训练仿真](skills/supernode-modeling/references/training-fidelity.md) 可用 `python -m supernode_sim training-fidelity examples/training_fidelity.yaml -o outputs/levels` 比较 10T/20T MoE 在 10 万、20 万卡上的步时、MFU 和 HBM。默认以 MGraph 调度代表卡的压缩阶段图，适合均衡初筛。`--mgraph` 按层展开，复用时序等价的 rank 状态。

**[下载 Chrome Trace 示例](docs/examples/training-fidelity/timeline.json)**，在 `chrome://tracing` 选择 **Load** 导入。汇总文件按模型、卡数和级别划分为 20 个独立进程。运行上面的命令后，也可以打开 `outputs/levels/operator_trace.html` 离线查看算子排行、放大时间线并下载单场景 JSON。[离线 HTML 示例](docs/examples/training-fidelity/operator_trace.html) · [算子占比图](docs/examples/training-fidelity/operator_breakdown.svg) · [Trace 轨道与分母说明](skills/supernode-modeling/references/training-fidelity.md#单步算子-trace)

查看[仅计算、仅通信和 Overlap 的整步占比](docs/examples/training-fidelity/step_activity.svg)时，在 Perfetto 或 Chrome 中展开“时间构成”轨道。压缩模式三项合计 100%。逐层全局模式还要加上最晚结束卡的空闲时间。L1–L4 的“Overlap · 重叠配对”轨道列出同时执行的计算和通信算子，`step_activity.csv` 保存起止时间。L0 只展示完全重叠假设下的理论分解。

通过 `--levels L0 L1 L2 L3 L4` 选择整步下界、算子与集合通信、分块与分包、缓存与拥塞控制、微操作与信用流控。L2–L4 在固定窗口内模拟局部机制，按工作量推算全步。详见 [L0–L4 仿真实现方案](docs/training-fidelity/README.md)、[五级训练结果](docs/examples/training-fidelity/report.md)和[仿真主机开销](docs/examples/training-fidelity/benchmark.md)。后者可用 `python scripts/benchmark_training_fidelity.py --repeats 11` 重跑。规模上限针对规则布局的 `training-fidelity`，原生 `simulate` 仍用于小规模完整事件追踪。

训练仿真的 `report.md` 和 Web 结果页均展示百分比堆叠图。完整数值记录在 `training_summary.json`，包含峰值卡 HBM 构成、平均步关键路径、各卡空泡、计算算子及暴露通信算子占比。可在仓库根目录运行 `python -m supernode_sim simulate examples/training_overlap_qos.yaml -o outputs/training-overlap` 复现这组 8 卡合成示例。[示例图表](docs/examples/training-overlap-qos/training_breakdown.svg) · [结果记录](docs/examples/training-overlap-qos/training_summary.json)

训练扩卡可运行 `python -m supernode_sim training-scaling examples/training_scaling.yaml -o outputs/training-scaling`。同一份校准配置生成基线和各留出点的预测、独立实测误差及分段图。随仓示例在 64、128、256 卡上保持每步 1,024 个 token，硬件与负载为合成配置。[跨规模训练验证与指标定义](skills/supernode-modeling/references/training.md#跨规模训练验证) · [64/128/256 卡结果](docs/examples/training-scaling/training_scaling.json)

**[预训练故障与故障恢复使用指南](docs/training-fault-recovery.md)** 汇总故障注入、恢复策略、适用条件和时延指标。可先查[按场景选模式](#预训练故障与故障恢复)，再用四卡示例定位一次中断，或用同一条故障轨迹比较万卡到十万卡的训练工期。

仓库原创代码采用 [MIT 许可证](LICENSE)，版权归 Guangyu Zhu 所有。第三方模型资料、论文和源码摘录的许可见[来源说明](docs/sources/README.md)。

`supernode_sim` 是面向架构分析的 Python 数值引擎。`supernode-modeling` skill 负责收集配置与解释结果；公式、通信映射和时序由可重跑代码执行。

需要解释链路排队或算子流水时，可独立启用[包级通信](skills/supernode-modeling/references/packet-simulation.md)和 [GEMM 微架构仿真](skills/supernode-modeling/references/tile-pipeline.md)。运行 `python -m supernode_sim simulate skills/supernode-modeling/assets/packet-training.synthetic.yaml -o outputs/packet-run` 查看四跳链路的 `packet_hops.csv`。[双卡联合对照](skills/supernode-modeling/references/tile-pipeline.md#双卡联合对照)演示如何把 MTE2、MTE1、Cube 和 FixPipe 分块流水绑定到训练图，比较单双缓冲与分包对步时的影响。

项目设计与实现：[整体架构设计文档](docs/simulation-architecture.md) · [函数级仿真流程图](docs/simulation-function-flows.md)。

训练仿真支持多层 FSDP 预取、梯度归约与反传重叠、异步 PP、FlashAttention 分块搬运和按流量类别配置 QoS。训练默认将每卡 HBM 的 90% 用于准入。`size-su` 可在固定全局 batch 下比较 DP 域大小和物理 rank 排布。[8 卡合成配置](examples/training_overlap_qos.yaml) · [运行与指标说明](skills/supernode-modeling/references/training.md)

训练新增预训练、SFT、DPO、PPO/GRPO 任务分类及专用参数：packing/监督标签、偏好双序列、rollout 长度与 batch、参考/奖励/价值模型、多轮更新和经验缓冲均进入可复跑配置。复用算子 trace/profile、通信及内存引擎，报告分列处理/有效/监督/生成 token 与阶段耗时；RL 当前采用共池串行、PP=FSDP=1。参数、限制和五类示例见 [训练任务指南](skills/supernode-modeling/references/training-tasks.md)。运行 `python skills/supernode-modeling/scripts/evaluate_training_tasks.py --output outputs/training-tasks` 可生成任务报告与敏感性对照，全部示例为 synthetic。

支持训练与固定负载推理、FP8/FP16 权重、FSDP2/CPU optimizer offload、MoE、标准与 latent KV、KV offload、Engram 查询、SU/SO 拓扑和有限候选搜索。Demo 与 10T 容量锚点是明确标注的合成配置；Kimi K3 / Ascend 950DT 案例使用公开结构和硬件资料，并分别标明运行时、拓扑及效率假设，不将型号名称当作实测校准。

训练与推理可通过 `hardware.kernel_traces` 将匹配的组件展开为串行子算子，显式输入 GEMM M/N/K、启动、HBM 访问和局部工作区，再使用现有 `kernel_profiles` 校准。结构化事件新增 `workload_shape`，区分 prefill 长度分布、decode 上下文及训练微批；预算训练的因果 attention 计算量也已与推理口径对齐。[参考仿真器映射](skills/supernode-modeling/references/reference-simulators.md) 和 [输入/复现说明](skills/supernode-modeling/references/operator-traces.md) 说明来源与边界；细化本身不证明实机预测误差下降。

```powershell
python skills/supernode-modeling/scripts/evaluate_operator_traces.py --output outputs/operator-traces
```

该实验生成训练/推理的前后配置、结果和流式一致性比较，全部为 synthetic，不用于硬件准确率声明。

支持将 CANN `npusim` 的单次 kernel `summary.json` 导入已展开的子算子：使用周期/频率得到内核服务时间，保留流水重叠语义与 HBM 争用，按二进制、tiling、shape/layout 和环境精确匹配。PV 功能仿真不进入性能校准；报告区分真机实测、仿真器预测、合成数据及旧的未注明来源记录。[采集、导入与限制](skills/supernode-modeling/references/npu-simulator.md)；无需 CANN 的合成复现：

```powershell
python skills/supernode-modeling/scripts/evaluate_npu_sim.py --output outputs/npu-sim
```

多机分级训练可选用 [Ascend v100 参考配置](examples/npu_sim/ascend-v100.yaml)。L0 约束整卡计算与 HBM，L1–L4 可接入同实现的 FP8 GEMM 时序，L2–L4 逐级加入矩阵流水、AIV/UB、指令发射、同步和尾波。查看 `report.md` 与 `ascend_pipelines.csv`，按[多机校准说明](skills/supernode-modeling/references/training-fidelity.md#ascend-多机训练)区分分析器假设、CA 和实测。第二条命令只演示合成校准。

```powershell
python -m supernode_sim training-fidelity examples/training_fidelity.yaml --ascend-profile examples/npu_sim/ascend-v100.yaml -o outputs/ascend-fidelity/model
python -m supernode_sim training-fidelity examples/training_fidelity.yaml --ascend-profile examples/npu_sim/ascend-ca.synthetic.yaml -o outputs/ascend-fidelity/ca
```

按用户指定的 [msModeling/ServingCast](skills/supernode-modeling/references/msmodeling-servingcast.md) 与 [湛卢训练参考](skills/supernode-modeling/references/zhanlu-training.md) 继续细化：新增 `serve` 请求到达、FCFS 成批与隔离多实例调度；训练新增 `metrics.training_accounting`，分开模型 F+B、重算、optimizer、辅助工作和各精度峰值归一指标。来源已固定到具体 revision，未照搬 mock 硬件参数或论文误差。服务能力及局限见 [serving.md](skills/supernode-modeling/references/serving.md)。

```powershell
python -m supernode_sim serve examples/serving_synthetic_model.yaml --serving examples/serving_synthetic_requests.yaml -o outputs/serving-example
python skills/supernode-modeling/scripts/evaluate_reference_simulators.py --output outputs/reference-simulators
```

第二条命令复跑 checkpoint 开关与 1/2 个隔离实例的 synthetic 对比。增加实例同时增加总硬件，不代表同资源加速；服务 P99 是指定输入和 FCFS 策略的有限样本分位数。

## 仓库内容与本地产物

| 目录 | 用途 |
| --- | --- |
| `supernode_sim/` | 仿真引擎、命令行入口和网页工作台 |
| `ascend950_titan/` | Ascend 950 单机训练与 trace 校准工具，打包和容器脚本依赖它与 `supernode_sim/` 同级 |
| `scripts/`、`skills/` | 运行与汇总脚本、HTML 报告模板、建模 skill 和使用说明 |
| `examples/`、`profiles/` | 示例配置和硬件参数 |
| `tests/` | 自动化测试和测试数据 |
| `docs/` | [网络需求草稿](docs/supernode-network-requirements.md)、架构设计、使用指南和参考资料 |
| `outputs/` | 本地仿真结果、报告、图表、检查点和日志，Git 忽略此目录 |

演示文稿和预览放在 `outputs/presentations/`，制作工作目录放在其下的 `workspaces/`。本地下载资料和构建产物分别归档到 `outputs/downloads/` 和 `outputs/build/`。pytest 默认将缓存写入 `outputs/pytest/cache/`。

## 网页仿真工作台

工作台新增 [DeepSeek V4.1 Pro 10T · FP4 512 卡 / EP128 案例](docs/fp4-512-case.md)：左侧 **FP4 案例** 进入 `/fp4-case.html`，默认 950DT 96 GB/卡，并提供 950PR 128 GB/卡变体。保留原 POD / DFlash 分阶段数值模型，可修改负载、运行、查看历史及下载结果。

在项目根目录启动本地网页，无需安装 Node.js 或前端依赖：

```powershell
.\.venv\Scripts\python.exe -m supernode_sim web
```

浏览器打开 **http://127.0.0.1:8765**。选择训练或推理预设，调整负载、并行布局、硬件、精度及 offload 选项，校验后点击开始运行。网页调用现有 Python 引擎，展示真实运行阶段、通信流量、容量、资源使用和事件时间线，并提供历史任务及报告下载。完整配置可通过高级 JSON 编辑器修改或导入。

新版网页提供“请求级服务”模式，支持独立请求表/JSON、隔离实例与成批参数、服务 SLO、双快照恢复、请求分位数和相对批次时间线。训练结果新增 FLOPs/MFU 账本，普通与服务结果均可查看实际算子展开和计时校准覆盖。所有指标来自原引擎；页面区分任务完成、请求失败和 SLO 未达标。详见 [网页使用说明](docs/web-interface.md)。

左侧“输入”页提供模型、拓扑、硬件、并行度和 Workload 的完整总览与编辑。修改同步到当前实验配置，统一校验后可直接运行；历史输入可以复制为新的可编辑配置，原任务快照保留。

也可运行 `snmodel web` 或 `python -m supernode_sim.web`；`--port 8766` 修改端口，`--output outputs/web` 指定任务保存目录。详细操作和指标口径见 [网页工作台使用说明](docs/web-interface.md)。

## 安装与快速运行

要求 Python 3.11+，依赖 Pydantic 2、PyYAML。当前实现也在 Python 3.14 上验证。

```powershell
python -m pip install -e ".[test]"
snmodel validate examples/demo_training.yaml
snmodel simulate examples/demo_training.yaml -o outputs/demo-training
snmodel simulate examples/demo_inference.yaml -o outputs/demo-inference
snmodel size-su examples/demo_inference.yaml --mode both -o outputs/su-search
snmodel feedback examples/demo_inference.yaml --search examples/feedback_inference.yaml -o outputs/demo-feedback
```

未安装 CLI 时，在项目根目录把 `snmodel` 替换为 `python -m supernode_sim`，其余参数不变。

批量搜索支持多核：在 `sweep`、`size-su`、`feedback` 命令后添加 `--workers 4`，用四个独立进程评估候选，保持候选顺序、失败诊断与数值口径。默认 `--workers 1`；小任务可能受进程启动开销影响，大图需按每个进程的内存占用控制并发。流式推理、自动并发与可复跑的性能对比见 [仿真器运行性能与资源](skills/supernode-modeling/references/resource-usage.md)。

当前工作区已在 `.venv` 安装 CLI，可直接运行 `.\.venv\Scripts\snmodel.exe`，也可先执行 `.\.venv\Scripts\Activate.ps1` 再使用 `snmodel`。

```powershell
python -m supernode_sim estimate examples/training_10t_fp8.yaml -o outputs/10t-fp8
python -m supernode_sim estimate examples/training_10t_fp16.yaml -o outputs/10t-fp16
python -m supernode_sim simulate examples/inference_10t.yaml -o outputs/10t-inference
python -m supernode_sim sweep examples/training_10t_fp8.yaml --axes examples/sweep_precision.yaml --mode estimate -o outputs/precision-sweep
python -m supernode_sim sweep examples/inference_10t.yaml --axes examples/sweep_active_params.yaml --mode estimate -o outputs/active-sweep
python -m pytest -q
```

10T 示例采用假设的巨容量设备，以较小 rank 数验证全局容量与流量。示例中的 2/4 TB HBM 和 64 TB 主机 DRAM **不是产品规格**；用于真实选型前应替换硬件和负载配置。大 FSDP communicator 的 ring 展开事件数随 rank 数平方增长，先用小规模案例验证配置，再逐步扩大事件仿真。

## PR 回归检查

[Supernode regression](.github/workflows/supernode-regression.yml) 在 PR 更新、合并队列和推送到 `main` 时运行。分支规则要求 `Supernode regression gate` 通过并与最新的 `main` 一起验证。该检查汇总 Linux / Python 3.11、Windows / Python 3.14 的全套 pytest，以及 Node 24 前端测试。任一组失败、取消或跳过都会阻止通过。使用 PR 提交后续变更。

流水线还会安装项目，检查主技能、拓扑子技能和本地文档链接，用安装后的 `snmodel` 校验训练配置、运行推理和 L0–L4 报告导出。复现时先安装上方测试依赖，再运行以下命令。

```powershell
python scripts/check_skill.py
python -m pytest -q -ra
node --test (Get-ChildItem tests/test_*.cjs).FullName
```

[分级训练数值基线](tests/fixtures/training_fidelity.csv) 来自提交 `008986e`，覆盖 10T / 20T 模型、10 万 / 20 万卡和五个级别。测试核对步时、MFU、HBM、暴露通信、链路流量和采样量。若建模公式有意变化，在 PR 中说明数值变化的依据并复核基线差异。主机耗时受运行环境影响，性能对照见[分级训练指南](skills/supernode-modeling/references/training-fidelity.md)。需本地归档材料的测试在材料缺失时会跳过，可在 pytest 摘要查看原因。

## 预训练故障与故障恢复

| 想回答的问题 | 建议入口 | 主要能力 |
|---|---|---|
| 掉卡、慢卡、主机复位、整 SU 失联或链路降速，训练损失多大？ | [原生按步](examples/training_reliability_atlas950.yaml) | 注入指定事件或采样随机故障，重算降级步时，比较全局回滚、同 SU 换备、HSDP 副本隔离与分级恢复 |
| 具体中断了哪个算子，迁移、重传、重算多少？ | [原生算子级](examples/training_reliability_operators.yaml) | 统计在途作废量、Host 读回、备路续传、梯度桶重归约、同代分片迁移及 MoE 专家前向补算 |
| 已有步时，如何选择检查点周期、备卡数量和恢复策略？ | [独立规模研究](examples/training_reliability_scaling.yaml) | 在相同有效 token 预算下比较工期、净吞吐、回滚和损失卡时。也可模拟[静默损坏后的可信回滚](examples/training_reliability_sdc.yaml)及最后一份 Host 快照丢失 |
| 是检测、建组还是数据搬运拖慢恢复？ | [控制面与数据面对照](examples/training_reliability_planes.yaml) | 分列控制面、数据面和重叠时间，单独核对作业全停、首次有效提交与满吞吐恢复 |

原生模式可在[网页工作台](docs/web-interface.md#预训练故障与故障恢复)选择“预训练故障”预设。独立研究用 `training-reliability` 命令。选择策略前先查[支持范围、配置方法和回退条件](docs/training-fault-recovery.md)。

<details>
<summary>展开复跑命令、策略对照脚本和输出位置</summary>

预训练可在固定有效 token 预算下比较故障恢复策略。普通 `simulate` 支持按物理卡、主机、超节点注入故障，也可以重算受损链路上的代表步。万卡和十万卡的共同轨迹对照用 `python -m supernode_sim training-reliability examples/training_reliability_scaling.yaml -o outputs/reliability/scaling`，生成工期分位、净吞吐、回滚 token 和损失卡时。[配置、示例与实测依据](skills/supernode-modeling/references/training-reliability.md)

**控制面与数据面恢复时延**在按步和算子级仿真中自动拆分。运行 `python -m supernode_sim training-reliability examples/training_reliability_planes.yaml -o outputs/recovery-planes/paired`，在 `training_reliability.csv` 中对比缩短控制流程和加快数据搬运的效果。恢复总时延扣除两面重叠，作业全停和首次提交另计。[指标与论文依据](skills/supernode-modeling/references/recovery-latency.md)

**控制面分阶段仿真**可用[四卡告警排队](examples/training_reliability_control.yaml)在 Web 或原生 `simulate` 查看检测、调度、屏障等待、成员确认与建链。运行 `python -m supernode_sim training-reliability examples/training_reliability_control_scaling.yaml -o outputs/control-plane/scaling`，在同一条掉卡轨迹上比较 16,384、98,304 和 196,608 卡的启动并发、建组并发和局部重启。[模型公式与校准方法](skills/supernode-modeling/references/control-plane.md)

**Ascend 950 通信域重建**可用[算子级示例](examples/training_reliability_hccl950.yaml)查看全局域、子域、传输通道和就绪等待。运行 `python -m docs.examples.compare_hccl_recovery`，在同一条轨迹上对照通用建组、Rank Table 冷建和快照恢复。示例时延为合成假设。[HCCL 与 HCOMM 源码、仿真差距及校准方法](docs/ascend950-hccl-recovery.md)

按故障类型比较 Step 重跑、进程热替换或热备重建链、全局检修重启，可运行 `python -m supernode_sim training-reliability examples/training_reliability_tiered.yaml -o outputs/reliability/tiered`。报告分列进程启动、通信建链、Host 内存检查点读写和首次提交时刻。[分级恢复算例](examples/training_reliability_tiered.yaml)

**算子级故障恢复**可运行 `python -m supernode_sim simulate examples/training_reliability_operators.yaml -o outputs/operator-recovery`。在 `report.md` 对比含周期保存的基准工期、首次提交和额外工作量，在 `training_recovery_events.csv` 查看故障时每条在途通信的已传字节、读回分片与重放算子。原生预训练用 `reliability.operator_recovery: {}` 开启，省略该字段沿用按步估时。[配置和计量边界](skills/supernode-modeling/references/training-reliability.md#算子级故障恢复) · [业界工作与原型对照](docs/training-recovery-survey.md)

**集合通信分块重传与改道**可运行 `python -m supernode_sim simulate examples/training_reliability_reroute.yaml -o outputs/reroute`。逐事件记录区分主路中断、备路续传和新流改道。运行 `python -m docs.examples.compare_link_recovery` 生成同一故障轨迹下的[策略对照](skills/supernode-modeling/references/training-reliability.md#集合通信分块重传与改道)，结果在 `outputs/reroute/comparison.csv`。

**DP 梯度桶局部重试**可运行 `python -m supernode_sim simulate examples/training_reliability_buckets.yaml -o outputs/buckets`。当通信发生瞬态故障且成员及 HBM 快照仍存活时，只重新归约受影响的梯度桶。运行 `python -m docs.examples.compare_bucket_recovery` 可生成六组策略对照和时间线，见 `outputs/buckets/comparison.csv` 和 `comparison.svg`。[配置、适用范围与计量](skills/supernode-modeling/references/training-reliability.md#dp-梯度桶局部重试)

**HSDP 副本迁移和 MoE 专家分区补算**用 `replica_restart` 从同一代、同一分片的健康卡读回权重与优化器状态。可选 `expert_replay` 额外保护前向输入和激活。运行 `python -m docs.examples.compare_replica_recovery` 对比九个场景，查看 `outputs/replica-study/comparison.csv` 和 `comparison.svg`。[八卡迁移](examples/training_reliability_hsdp_peer.yaml) · [四卡专家补算](examples/training_reliability_experts.yaml) · [配置与计量](skills/supernode-modeling/references/training-reliability.md#hsdp-副本迁移与-moe-专家分区补算)

</details>

## 输出和指标

大型参考实验需要支持中断恢复时，可使用下面的运行器。它输出阶段进度，并在数值仿真结束后提交压缩 JSONL 检查点：

```powershell
python -u scripts/run_reference_experiment.py examples/kimi_k3_ascend950_training_muon_128.yaml -o outputs/kimi-k3-ascend950-training-muon-128
```

再次执行相同命令，会验证配置与数值模块指纹并跳过已完成的数值执行，继续重建图和导出报告。检查点位于输出目录的 `checkpoint/`；恢复报告仍需读取记录，但不会一次性将全部原始日志载入内存。

超过 50,000 条事件或张量分配的大场景，默认导出全部汇总、实际峰值构成及模型明细，并精简重复的通信临时记录。`result.json` 和报告会列出原始、导出及省略行数。要导出完整原始记录，可在 `estimate` / `simulate` 后添加 `--full-detail`；这不会改变数值计算，只改变导出明细。

每次 `estimate`/`simulate` 输出：

- `report.md`：中文结论、容量、网络分类、SLO 和假设。
- `result.json`：版本化结果、完整参数来源、配置哈希与详细指标。
- `config.resolved.json`：包含校准值的独立可重跑配置。
- `resources.csv`、`memory.csv`：资源访问量、容量/速率和峰值。
- `latency_breakdown.csv`：TTFT / TPOT（TPOP）的计算、node 内 / scale-up / scale-out / 其他通信、显式同步、调度槽位、内存准入等待和资源争用，单位秒；搜索输出包含逐候选标识。中文报告和网页使用毫秒展示相同拆解。
- `operator_breakdown.csv`：推理 TTFT / TPOT 和训练步的逐算子耗时、占窗口比例，以及算子内计算、通信、访存、启动、等待、争用和未细分服务的秒值与比例。报告与网页同步展示完整排行；按关键路径和限制资源归因，重叠的计算/访存不重复相加。训练使用平均步、首步与稳态步；[详细口径](skills/supernode-modeling/references/latency-breakdown.md)。
- 仿真另有 `events.csv` 和可在 Perfetto/Chrome Trace 中导入的 `timeline.json`。
- 预训练故障试验另有 `training_reliability.csv` 和 `training_reliability.json`。启用算子级恢复时，首条试验的恢复相关算子在 `training_recovery_events.csv`，基准训练图仍见 `events.csv`。[各项读数与统计范围](docs/training-fault-recovery.md#核对恢复时延与训练损失)

单位是 byte、second、FLOP；报告容量 TB 使用十进制。`unit` 是资源速率单位，`work_unit` 是累计工作量单位。

推理不模拟请求到达队列：TTFT 从开始执行计时；每请求 TPOT 为首 token 后的平均间隔；批量 SLO 使用请求中最大的 TTFT 和 TPOT。输出长度为 1 时 TPOT 为 null。`throughput_tokens_s` 为本次完整执行期间产生的输出 token 数/耗时，输入吞吐另列；Feedback 另以首 token 后的输出数和对应执行时间窗计算 Decode 吞吐。训练报告首次、后续平均以及逐步耗时。

`tpop_s` 是 `tpot_s` 的同值输出别名。`metrics.latency_breakdown` 沿决定各指标的请求关键依赖路径归因，各分项可加和为总时延，不累加并发 rank 的耗时或重复计入已归因上游依赖的同步等待。通信按实际路径限制资源分类，资源争用独立列出；估算、训练、未完成执行及未定义指标显示不可用。具体字段与口径见 [时延拆解说明](skills/supernode-modeling/references/latency-breakdown.md)。

`estimate` 给出必要下界，不声明 SLO 已满足。其乐观内存时间线忽略争用，不能作为通用容量下界；搜索只用固定驻留内存和严格性能下界剪枝，再仿真候选。

CLI 退出码：0 成功；2 输入缺失/非法或图错误；3 容量不可行/SLO 失败。扫描保留每个失败候选；搜索没有可行候选时在 JSON 中报告 `no_feasible_candidate`。

## 配置与 Python API

完整字段及约束由 schema 导出：

```powershell
python -m supernode_sim schema -o outputs/config.schema.json
```

```python
from supernode_sim.config import load_config
from supernode_sim.analysis import run

config = load_config("examples/demo_inference.yaml")
result = run(config, mode="simulate")
print(result["metrics"])
```

Attention 和路由专家可在同一批 NPU 上分别组网。每个外层 DP 副本的流水段卡数满足 `tp × cp × attention_dp = expert_tp × ep × expert_dp`。普通部署的总卡数为流水段卡数乘 `pp × dp`。例如 8 张卡可以同时支持 Attention TP2、CP2、两个请求副本，以及 MoE EP8、专家 TP1。设定 `expert_tp` 即可选择独立分组，完整算例见 [8 卡共池配置](examples/independent_parallel_groups.yaml)。

原有配置继续使用 `[dp, pp, ep, tp]` 排布，Attention 和专家沿用相同 TP。两种布局都支持用 `rank_order` 指定物理放置。`batch_size` 表示每个外层 DP 副本的 microbatch 或推理 batch。字段与执行策略见 [并行组说明](skills/supernode-modeling/references/configuration.md#attention-和专家并行组)。

训练可在 `PP=1、DP=1` 时组合 CP、EP 和 FSDP。通过 `execution.fsdp_domain` 选择 FSDP 或 FSDP2，并独立指定稠密参数和路由专家的分片度或物理组。单独使用标量 `fsdp` 时仍按外层 DP 子组执行。[8 卡训练配置](examples/training_cp_ep_fsdp.yaml) · [域与通信口径](skills/supernode-modeling/references/training.md#无流水线的-cpep-与-fsdp-训练)

PD 分离使用两个布局相同的独立物理池，DP=PP=1，总卡数为单池卡数的两倍。`prefill_ranks` 和 `decode_ranks` 指定各池的物理编号。

精度分别配置：`weight`、`compute`、`gradient`、`master`、`optimizer`、`kv`、`weight_transfer`、`activation`、`communication`。只有明确修改才改变其他张量精度。FP8 activation 通信当前采用共享静态 scale 假设；FP8 权重/KV 的 scale 与 offload 元数据另计。

10T 基准：FP8/FP16 权重分别为 10/20 TB；FP16 梯度 20 TB、FP32 主权重 40 TB、FP32 Adam m/v 80 TB，基础状态共 150/160 TB。CPU optimizer offload 的主权重与 m/v 共 120 TB。若全参数每步更新，梯度下传 20 TB，FP8/FP16 权重回传 10/20 TB；metadata、复制、暂存与实际路径另计。

## 模型导入与校准

面向不同 Ascend 环境，现支持 [多环境响应曲线](skills/supernode-modeling/references/ascend-runtime-adaptation.md)：`hardware.calibration_context` 区分 SKU、CANN/HCCL、驱动、runtime、transport 和计时模式；`collective_models` 在相同条件的实测 payload 范围内插值，不再要求每个消息量都恰好命中单点 profile。通用 `build_runtime_calibration.py` 可导入 HCCL/其他后端的归一化数据，分环境生成校准包，隔离训练与验证；HCCL transport 数据与 MoE 全调用边界分别进入执行图。kernel profile 也可附环境和结构元数据约束。采集口径见 [Ascend 实测指南](skills/supernode-modeling/references/ascend-measurement-sources.md)。

```powershell
python skills/supernode-modeling/scripts/build_runtime_calibration.py skills/supernode-modeling/assets/runtime-calibration.synthetic.json --output outputs/ascend-runtime-adaptation
```

这份双环境示例全部是 synthetic，只验证泛化接口、插值和超范围回退，不代表 A2/A3/950 实测精度。

希望数值更贴近真实运行时，使用 [执行模型拟合](skills/supernode-modeling/references/runtime-fitting.md)：MoE dispatch/combine 可独立指定通信精度及元数据字节；collective profile 保留实际传输和争用，并提供包含启动/转换边界的服务时间约束。`python skills/supernode-modeling/scripts/fit_deepep_collectives.py --output outputs/deepep-fit` 使用 DeepEP 公开微基准，按 EP16/32 拟合、EP64/128 留出，输出前后预测及可复用 profile；本轮四个留出点平均绝对相对误差为 23.19% → 3.96%。这是特定通信阶段拟合，不代表整网 serving 已达到相同精度。

硬件拓扑进一步支持 `hardware.io_groups`（物理 GPU/NPU 到独立或共享 NIC/PCIe 的约束、SO 与 offload 争用）、显式多路径的 `routing_algorithm: ecmp_hash`，以及需要逐层速率输入的 A3 HiAM/SIO/HCCS 拓扑生成器。新 profile 锁定硬件、rank 和完整 peer 矩阵，避免换接线后误套旧时延。运行 `python skills/supernode-modeling/scripts/evaluate_hardware_topology.py` 可复现路径和容量检查；[配置、公开架构依据及数值边界](skills/supernode-modeling/references/hardware-topology-fitting.md) 区分了模型检查与实机拟合精度。

与真实推理比较时，可使用新增的 [公开 benchmark 证据与差距分析](skills/supernode-modeling/references/public-benchmark-validation.md)：包含 DeepInfer、NVIDIA、Ascend 的固定来源数据和标准库比较脚本，逐项检查模型、硬件、软件、负载与指标口径；条件缺失时输出 `not_comparable`，不自动拟合效率。`public` 来源中的作者估算另标 `evidence_kind: estimate`，不充当实测。

SO 网络新增可选 `hardware.scale_out.host_injection_Bps`，独立表达多 NIC 主机每方向聚合能力，避免主机内所有卡被限制在一份单卡注入带宽中。单卡注入、共享上联和显式链路限制仍然生效；未设置时保留原行为。具体配置和公开规格依据见上述说明。

```powershell
python -m supernode_sim import-hf path/to/config.json --overrides path/to/model-overrides.json -o outputs/imported-model.json
```

导入结果是模型片段与 `missing_fields` 清单，合并到完整场景后再验证。HF 配置未提供的参数总量、活跃量和 MoE 结构不会按名称推测。各参数来源记录在 `sources`，状态可为 `assumed`、`public`、`user`、`measured`。

场景中可设置 `calibration: calibration.example.yaml`，路径相对于场景文件。校准文件仅接受 `hardware` 覆盖项和 `source`；解析后的输出配置已嵌入覆盖值，不依赖原校准文件。

`hardware.kernel_profiles` 支持按 kernel 名称提供实测条目列表，每条包括 `flops`、`memory_bytes`、`duration_s`，可选 `dtype`、`phase` 和 `startup_s`。仅匹配相同工作量；未匹配项保留解析模型并报告。`duration_s` 是不含事件启动延迟的独占服务时间，不能低于物理计算/带宽下界。`startup_s` 给出时替换原启动开销，省略则保留原值，不能把同一启动时间重复计入两个字段。匹配后保留真实 FLOPs、共享 HBM 争用与计算流串行约束；用测量时间替换粗略效率限制。

普通图与流式执行均在 `model_metadata.kernel_calibration` 报告实际匹配数量、覆盖率和 prefill/decode 分项；只有发生匹配才标记部分 kernel 校准。可选 `hardware_name`、`calibration_context`、`metadata_match` 限制适用范围，旧记录仍标 unguarded；没有声明的 shape/版本不会自动验证。事件覆盖率不代表端到端精度。实测对齐流程见 [运行时校准](skills/supernode-modeling/references/runtime-calibration.md)，K3/950DT 的公开投机 decode 参考及计时限制见 [来源核验](skills/supernode-modeling/references/kimi-k3-runtime-evidence.md)。

可用随 skill 提供的标准库工具分析逐 token 实测 trace，输出 TTFT、请求 TPOT、E2E、独立 ITL 分布、吞吐和联合 SLO goodput，并显式计数 warmup、失败与未完成请求。以下示例为 synthetic，只验证工具，不能用于硬件校准：

```powershell
python skills/supernode-modeling/scripts/analyze_inference_trace.py skills/supernode-modeling/assets/inference-trace.example.json -o outputs/trace-metrics.example.json
```

decode 的 KV 问题需要分开分析前缀复用、设备页驻留与硬件缓存命中。当前静态 `kv_offload_fraction` 不代表动态命中率；HBM 驻留的 KV 仍有读带宽成本。自动前缀复用、KV 淘汰/抢占/重算和 L2 命中尚未模拟，不能用一个命中率直接缩放 TTFT/TPOT。

## 设计搜索与建模边界

`targets.candidate_npu_counts`、`candidate_su_sizes`、`parallel_candidates` 定义有限候选集。多域搜索必须给定 `total_npus` 或 `max_total_npus`。普通模式未指定并行候选时固定 TP/PP/EP/FSDP，并按总卡数推导 DP；PD 保持 DP=PP=1，按双池总量校验，物理池映射不会随候选被偷偷改写。候选数量上限由 `max_candidates` 控制，结果只声称该集合及指定调度下的最小值。

`feedback` 在固定模型、硬件和物理拓扑上输入 TTFT/TPOT 上限，联合搜索 TP、SP、EP、Prefill 长度及 Decode batch，优先最大化满足目标的 **Decode 吞吐量**：

```powershell
python -m supernode_sim feedback examples/demo_inference.yaml --ttft-s 1 --tpop-s 0.05 --prefill-lengths 32 64 128 --decode-batch-sizes 1 2 4 8 --output-length 4 -o outputs/demo-feedback
```

`--tpop-s` 是 `--tpot-s` 的别名，单位均为秒。也可用 `--search examples/feedback_inference.yaml` 传入搜索规范。默认固定原 PP/DP 并枚举用满设备的合法 TP/EP；SP 共用 TP rank，开启时 degree=TP，只在当前引擎支持时枚举。精度、offload、rank 放置、硬件链路与容量保持不变。Prefill 和 Decode 共享候选的固定 batch，完整运行后同时检查 TTFT、TPOT、内存和原有完整执行吞吐 SLO。

Decode 吞吐为所有请求首 token 后的输出 token 数，除以最早首 token 到最晚末 token 的时间窗；DP=PP=1 时为 Decode 阶段时间，其他并行布局可能包含与未完成 Prefill 的重叠。吞吐最优候选的输入长度和 batch 不一定是各自最大值。未显式给出长度/batch 时，取 1、2、4 等至原输入长度最大值/原 batch 并包含端点；原配置输出长度不一致时，必须显式给出至少为 2 的 `--output-length`。最优只在声明的有限候选集内成立，超过 `max_candidates` 会在仿真前拒绝，不截断或假定单调。

Feedback 输出候选 CSV、失败诊断、Pareto 与布局可行边界，并在有解时生成可复跑的 `best.config.json`。`--engine auto` 为结构化 DP=PP=1 场景选择流式完整运行，启用包级通信、投机解码、Megakernel 或 PD 分离时使用普通仿真。PD 布局按双池总卡数校验并保留物理映射。字段、Python API 与报告口径见 [Feedback 使用说明](skills/supernode-modeling/references/feedback.md)。

- 参数总量/活跃量是声明的预算；层级算子是架构近似，并非某个框架的精确执行 trace。
- Dense 参数在 EP 间复制，expert 参数按 EP 划分；专家默认均匀路由。稀疏 decode 的权重读取按预期触达专家量估算。
- 训练采用非交错 1F1B；checkpoint、reshard、同步与预取策略影响实际事件图。
- 推理为固定变长 batch，完成的序列不再 decode；latent KV 按明确配置的 latent/RoPE 张量计算，TP 复制假设记录在报告。
- Clos/Fat-tree 模板使用单 spine，支持显式有向链路、共享容量和路由覆盖。可选包级仿真沿固定路径逐跳排队，未模拟拥塞控制或逐包 ECMP 喷洒。
- 事件采用 roofline 和归一化 max-min 资源共享。缓存报告是算子工作集及访问量；不据此声称 L1/L2/L3 最优容量或精确 MTE 通道数。
- 投机推理支持显式 draft/profile 与接受数驱动的同步 batch 轮次模型，不模拟接受率算法或具体 DSpark 内核。PD 支持两个独立池、同布局状态交接。当前没有异构池重分片、expert offload、生产排队尾延迟和整芯片指令级仿真。

## UBL 集群的多轨 SO 拓扑

各档配置均沿用 12 月 8 日研究的物理 SU，每槽 16 卡、每个 UBL 8 槽，域内 SU 叶脊网络每卡单向注入 320 GB/s。8k 与 16k 档每卡有一条标称 50 GB/s、有效 40 GB/s 的 SO 接入链路，8 轨共享脊层。10 万与 20 万卡档按每 group 8 个 UBL 安装，SO 使用两层 Clos。

| 集群档位 | 实际卡数 | SO 轨数 | SO 可达范围 |
| --- | ---: | ---: | --- |
| 8k | 8,192 | 8 | 各轨共用脊层，所有卡互通 |
| 8k 扩容 | 16,384 | 8 | 两个模块内所有卡互通 |
| 10 万 | 102,400 | 16 | 100 个 group，同号卡互通，每轨 6,400 卡 |
| 20 万 | 204,800 | 16 | 200 个 group，同号卡互通，每轨 12,800 卡 |

当前配置按单向十进制字节率（GB/s、TB/s、PB/s）计算。在 10 万和 20 万卡档，每张 NPU 以一根标称 50 GB/s 的 SO 线接入。每个 group 有 8 个 128 卡 UBL，共 1,024 张卡。组内按 8 个下层接入单元建模，每个单元服务两个相邻的 PC16 位置号，并为两个位置提供独立逻辑轨。各组访问相同的 16 条上层轨，同号跨组可达，异号依旧隔离。

| 从 UBL 到二级轨 | 物理接线 | 单向有效带宽 |
| --- | --- | ---: |
| 8 个 UBL → group 接入 | 1,024 × 50 GB/s，按 80% 利用率 | 每卡 40 GB/s，每组共 40.96 TB/s |
| group → 共用的 16 轨 | 64 × 800 GB/s 组侧预算，均分为每轨 4 根，每个下层单元 8 根 | 每组每轨 2.56 TB/s，每组共 40.96 TB/s |
| 各 group → 全网上层 | 16 轨，每轨 128 台交换机，每台有 128 个 50 GB/s 口，启用 100 个 | 每台 4 TB/s，每轨 512 TB/s，全网共 8.192 PB/s |

50 GB/s × 128 × 8 与 64 × 800 GB/s 在每个 group 边界上均为 51.2 TB/s。上层共安装 2,048 台交换机、262,144 个物理端口，启用 204,800 个 50 GB/s 口。200 组的三个截面（NPU 出口、组侧上联、上层启用端口）均为单向标称 10.24 PB/s，有效 8.192 PB/s，容量比为 1∶1∶1。100 组使用同一上层配置，组侧与上层的有效容量分别为 4.096 和 8.192 PB/s，比例为 1∶2。两档全群均衡跨组时，每卡有效速率均为 40 GB/s。组侧 800 GB/s 口和上层 50 GB/s 口按单向聚合容量衔接，跨组流量在对应的轨上计费一次。

从仓库根目录运行以下命令可生成四档原生硬件配置、逐卡双向路由验证和训练布置结果。

```powershell
python scripts/build_ubl_rail_profiles.py --verify-all
python scripts/run_ubl_rail_study.py
```

硬件配置、端口清单和逻辑路由检查写入 `outputs/ascend-ubl-16rail-GBps-clos/`。生成的 YAML 可用作场景的 `calibration`，场景的并行布局需匹配实际卡数。默认生成器选项为 `--fabric byte-ports`。可用 `--fabric switch-50g` 复现前一版较低的端口速率，用 `--fabric balanced` 或 `--fabric pc16` 复现更早的硬件配置。

训练入口从 `outputs/ascend-ubl-study-100pct-20261208/` 读取原研究的模型、工作负载、排卡和计时脚本。默认复跑 950DT 的 SU128 和 SU1024 有线配置，两者的物理 SU 均为 128 卡 UBL。连续排卡的 CP256、CP512 需要跨 UBL 访问异号卡，因此不可达。跨 UBL 的同号专家分片与梯度同步可继续走 SO。各布置的准入与计时见 `outputs/ascend-ubl-16rail-GBps-clos/study/metrics.csv`。

### 逐层权重更新与通信暴露

运行 `python scripts/run_ubl_layer_study.py` 在同一份 PC16 硬件配置上对照步末集中更新与逐层 Adam。每层的梯度完成 FSDP 和副本同步后才更新该层权重，模型允许同步和 Adam 与反向顺序中的下一层计算重叠，并在步末排空最后一层。报告使用同质层和单层待更新梯度缓冲的近似，分别列出通信暴露、被覆盖的梯度同步及被覆盖的 Adam 服务时间。

离线报告位于 `outputs/ascend-ubl-16rail-GBps-layerwise-20261211/report.html`。其中的 10T / 102,400 卡专项同时提供固定 HSDP 和调度的对照、按有效 MFU 择优的结果，以及未通过 SO 可达性检查的负载。两种策略各自的完整结果和候选表与报告一起导出。

## 可选加速特性

在场景顶层 `features` 中选择策略，或用 `--features <文件>` 传入独立对象。统一入口整合量化、checkpoint、optimizer/KV offload、FSDP、SP、Adam/Muon，以及结构化 CSA/HCA/KDA、DSpark 类 draft/verify 轮次。旧 canonical 配置继续有效，冲突会明确报错；resolved 配置只保留 canonical 字段。

```powershell
python -m supernode_sim list-features
python -m supernode_sim simulate examples/features/synthetic-training.yaml -o outputs/features/training
python -m supernode_sim simulate examples/features/synthetic-attention-base.yaml --features examples/features/synthetic-attention-features.yaml -o outputs/features/attention
python -m supernode_sim simulate examples/features/synthetic-dspark.yaml -o outputs/features/dspark
```

这些小示例全部是 synthetic，不代表真实硬件 benchmark。报告和 JSON 的 `model_metadata.feature_plan` 列出实际选择与限制。CSA/HCA 计入压缩池、滑窗、索引/选择、评分暂存及索引 TP 通信；训练保留/重算相关状态，但不包含完整 DeepSeek V4 的 mHC 或 indexer 辅助训练目标。投机模式计入 draft prompt 准备、draft 成本、完整 verify query、接受/回滚与临时状态，并按实际输出 token 计指标；同步等长 batch、DP=PP=1，支持普通 `simulate` 与 `run_streaming` API；后者保留原生投机轮次并按组件边界分块。

开启特性不保证更快：offload 可能增加传输，checkpoint 增加重算，投机有 draft/验证成本。融合与图执行通过具体 kernel profile 表达，不能用通用倍数。参数、可用组合、示例与证据边界见 [feature 输入说明](skills/supernode-modeling/references/features.md)。

`features.megakernel` 将合法的同 rank/层/阶段串行 kernel 链合成事件，显式建模融合启动、受限 HBM 访问节省和可选 fused profile；保留所有分配，按保守生命周期计算峰值。`features.prefill_decode_disaggregation` 将 prefill 与 decode 放置到不同 NPU 池，计入双份驻留及实际状态/首 token ID 交接。两者可组合，普通 `simulate` 支持，streaming 会明确拒绝。

```powershell
python -m supernode_sim simulate examples/features/synthetic-megakernel.yaml -o outputs/features/megakernel
python -m supernode_sim simulate examples/features/synthetic-pd.yaml -o outputs/features/pd
```

新增示例仍为 synthetic。报告列出融合匹配覆盖率，以及 PD prefill、交接、首个 decode 间隔和交接后 decode 时间；固定 batch 并不模拟 P/D 池的在线队列或调度收益。

## 使用 Skill

可复用 skill 源码在 `skills/supernode-modeling/`。使用该 skill 的运行环境必须能访问本项目或已安装的 `supernode_sim` 包；安装 skill 时复制完整目录到个人 skills 目录，包括 `subskills/`。项目不会自动修改全局 Codex 配置。

调用 skill 默认先自动准备并打开现有仿真网页：检查页面与 Python 环境，启动或复用匹配的本地服务，然后进入可编辑的“输入”页。启动脚本位于 `skills/supernode-modeling/scripts/launch_frontend.py`，复制 skill 时一并保留 `scripts/`。前端使用项目内同一份静态资源，无需 npm 构建；自动启动过程不会自行提交仿真。用户明确要求只用 CLI 时继续使用原命令。详细流程见 [Skill 前端自动启动说明](skills/supernode-modeling/references/frontend.md)。

```powershell
python skills/supernode-modeling/scripts/launch_frontend.py --project-root .
```

命令输出经过检查的实际页面 URL、输出目录与日志位置；端口占用时在有限范围内避让，默认使用独立的 `outputs/skill-web/<端口>/` 保存任务。

可以直接在任务中引用 `skills/supernode-modeling/SKILL.md`，请求分析、调整场景或运行参数扫描。Skill 接受模型、负载、并行策略、scale-out 域划分与 SU/SO 网络拓扑，数值分析调用现有引擎。自然语言生成拓扑由内置子 skill [supernode-topology](skills/supernode-modeling/subskills/supernode-topology/SKILL.md) 处理：先生成独立 topology spec，再编译为原生硬件片段或完整场景，并按生成链路给出拓扑图。

例如：“4 个超节点，每个 2 张卡，前两个在 SO 域 A、后两个在域 B；SU 用 full-mesh，SO 用 Clos，两域双向 400 Gbit/s 连接。”子 skill 会区分 4 个 SU 域与 2 个 SO 域，补齐会影响计算的链路参数及其来源，不从型号推测拓扑。完整输入契约见 [拓扑输入说明](skills/supernode-modeling/references/topology.md)。

从项目根目录运行示例：

```powershell
python skills/supernode-modeling/subskills/supernode-topology/scripts/build_topology.py --schema -o outputs/topology.schema.json
python skills/supernode-modeling/subskills/supernode-topology/scripts/build_topology.py skills/supernode-modeling/subskills/supernode-topology/examples/two_domains.yaml -o outputs/topology.hardware.yaml
# 与已有完整场景合并时添加 --base path/to/scenario.yaml；并行乘积必须匹配新卡数。
python skills/supernode-modeling/subskills/supernode-topology/scripts/build_topology.py path/to/topology.yaml --base path/to/scenario.yaml -o outputs/scenario.topology.yaml
python -m supernode_sim validate outputs/scenario.topology.yaml
python -m supernode_sim simulate outputs/scenario.topology.yaml -o outputs/topology-simulation
```

`topology.hardware.yaml` 仅为硬件/来源/假设片段。SO 域成员是编译器输入，不能直接添加到严格的引擎配置中；编译器展开完整有向链路并使用 `routing_policy: su_so`，同 SU 仅走 SU 边、跨 SU 仅走 SO 边。生成图绑定卡数与域成员，改变域划分的搜索候选需逐个重新编译。子 skill 也可整目录单独安装后以 `$supernode-topology` 调用；仅随父 skill 安装时，由父 skill 读取其入口。


### 检查 Skill 来源

主技能、拓扑子技能和各自的 Markdown 参考文档带有独立的来源注释。正常渲染时注释不可见，读取文件源码的 AI 和本地脚本可以识别。拿到待查原文件或目录后，从仓库根目录运行下方命令，将路径换成待查材料的位置。

```powershell
python skills/supernode-modeling/scripts/skill_watermark.py check "path/to/candidate"
```

- `watermarks` 给出已知标记所在文件、行号及对应的原文路径。`report` 代表技能交付物的通用标记。
- `text_matches` 列出需要人工比对的原文和待查行号。脚本忽略大小写、空白和标点，要求同一篇文档中至少有两个不同且不重叠的 24 字符片段，每段至少含 8 个汉字。重复一个片段不累计。
- `scanned` 记录已检查的文件数。退出码 0 表示有线索，1 表示未命中，2 表示出错。目录扫描递归读取常见的 UTF-8 文档、图形源码、Python 和 YAML 文件，检查 `errors` 了解未读成功的文件。

技能自带的运行时校准、DeepEP 拟合、硬件拓扑评估、参考仿真器对照和训练任务评估脚本会自动标记新生成的 `report.md`。单独运行仿真引擎不添加技能标记。

通过技能交付其他新报告时可运行 `python skills/supernode-modeling/scripts/skill_watermark.py stamp outputs/demo-inference/report.md`。此命令只给明确列出的 Markdown、HTML、SVG 或 Mermaid 文件追加注释，重复运行不会重复添加。保留原始配置、数值结果和已有签名文件。

检测只在本地进行，无联网回传或使用者标识。公开标记可以被复制或删除，文本重合也可能来自正常引用。请结合原文件和版本记录复核。只读过资料、完全改写或只提供截图时，可能没有可检测的线索。

## Kimi K3 组件存储与 Ascend 950DT 样例

新增结构驱动的存储账本：WordEmbedding、PreNorm、PostNorm、MLA、KDA、Dense、MoE、Output layer 及实际存在的 AttnRes；逐组件区分权重、梯度、master、Adam m/v、Muon momentum、activation、KV/递归状态、量化元数据和工作区。`model.architecture` 从张量形状推导参数，旧的纯参数预算模型保留 Unassigned，不伪分配组件。

案例基于 [Kimi K3 官方配置快照与来源](docs/sources/README.md) 和 Huawei 950DT 公开规格：单芯片 144 GB、4 TB/s；64 NPU 是 Atlas 950 单柜切片，最大整域为 8192 NPU。单位、带宽方向、Host DDR/H2D/SO 和算子效率中的假设分别记录；不是已校准的实机性能复现。

```powershell
python -m supernode_sim validate examples/kimi_k3_ascend950_fp8.yaml
python -m supernode_sim simulate examples/kimi_k3_ascend950_fp8.yaml -o outputs/kimi-k3-ascend950-fp8
python -m supernode_sim estimate examples/kimi_k3_ascend950_fp16.yaml -o outputs/kimi-k3-ascend950-fp16
python -m supernode_sim estimate examples/kimi_k3_ascend950_mxfp4.yaml -o outputs/kimi-k3-ascend950-mxfp4
python -m supernode_sim estimate examples/kimi_k3_ascend950_training_muon.yaml -o outputs/kimi-k3-ascend950-muon
python -m supernode_sim estimate examples/kimi_k3_ascend950_training_muon_128.yaml -o outputs/kimi-k3-ascend950-muon-128
```

FP8/FP16 是对同一官方模型结构重新指定精度的设计对比；MXFP4 样例单独表达发布模型的 routed expert 混合存储，计算仍是显式假设。文本 backbone 排除 vision encoder、projector 和训练 MTP。64 NPU 训练案即使 optimizer offload 也可能因权重和梯度超出 144 GB 而不可行，保留该结果；128 NPU 案增加 FSDP2 作为容量替代方案，其两个 SU 域的划分是分析假设。

MLA 缓存默认采用明确标注的 `compressed` 优化布局：每 token 保存 512 + 64 元素。官方 Hugging Face 参考实现保存展开后的 K/V；使用 `examples/sweep_kimi_k3_kv_layout.yaml` 可比较 `compressed` 和 `expanded` 容量/访存。布局选择目前改变存储账本与访存需求，不能据此声称已经校准两种 kernel 的真实耗时。NoPE 不会移除配置中的 64 维 key 投影。

[Skill 的组件分析说明](skills/supernode-modeling/references/memory-breakdown.md) 和 [样例选择及校准边界](skills/supernode-modeling/references/ascend950-kimi-k3.md) 给出报告的加和口径、Muon 参数组策略和实机校准需要的数据。不同组件的独立峰值不能相加当作同一时刻设备峰值。

### 按仿真时间调整带宽

在硬件配置的 `bandwidth_schedules` 中填写资源 ID 和按时间递增的 `[秒, 有效字节/秒]`。例如下面的配置让共享出口在第 4 ms 降至 5 GB/s，在第 8 ms 恢复至 10 GB/s。首次变更前使用资源的初始有效带宽，最后一次变更持续到仿真结束。资源 ID 可在仿真输出的 `resources.csv` 中查看。

```yaml
hardware:
  bandwidth_schedules:
    "shared:egress": [[0.004, 5000000000], [0.008, 10000000000]]
```

带宽使用十进制 B/s，数值已经包含链路效率。资源利用率等于已完成工作量除以该资源在整个模拟窗口可提供的累计服务量。流式推理跨层沿用同一时钟，独立 decode 实验从自身的零时刻开始。Serving 以首个请求到达为零时刻，所有后续批次沿用该时间表。当一次传输的瓶颈中途切换时，延迟报告把其独占服务时间归入主导时长最长的瓶颈域。

两条物理支路经过同一个出口时，在两条 `explicit_links` 上设置相同的 `shared_group: egress`。在仓库根目录运行 `python -m examples.bandwidth_overlap`，可复现 100 MB 传输中途变速，以及两笔 50 MB 传输与独立计算重叠的四组对照。示例分别输出通信完成和整个任务完成的时刻。[可运行示例](examples/bandwidth_overlap.py)
