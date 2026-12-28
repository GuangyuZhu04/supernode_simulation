# 训练仿真实验

[文档目录](../README.md) · [项目首页](../../README.md)

第一次运行可以从 [8 卡训练](#分析步时与扩卡收益)开始，先看显存和时间花在哪里。评估十万卡级的均衡 MoE 布局时，直接看[分级训练](#比较大规模训练方案)。如果关心掉卡后何时能恢复训练，参阅[预训练故障与故障恢复](training-fault-recovery.md)。

按[使用方法](../../README.md#使用方法)准备环境。以下命令均从仓库根目录运行。示例采用合成参数，用来比较方案和核对时序，实际集群的性能需要独立测量验证。

## 分析步时与扩卡收益

先运行 [8 卡训练场景](../../examples/training_overlap_qos.yaml)，在 `report.md` 查看峰值卡的 HBM 构成、各卡空闲时间和关键路径上的通信。[示例图表](../examples/training-overlap-qos/training_breakdown.svg) · [完整数值](../examples/training-overlap-qos/training_summary.json)

```powershell
python -m supernode_sim simulate examples/training_overlap_qos.yaml -o outputs/training-overlap
```

训练默认按每卡 HBM 的 90% 判断容量是否足够。需要比较不同的预取层数、梯度归约时机或流量优先级时，按[配置说明](../../skills/supernode-modeling/references/training.md#通信重叠容量与排布)逐项调整。同一配置也可以用 `size-su` 在全局 batch 不变的前提下比较数据并行域大小和物理卡排布。

要比较扩卡收益，换用[固定工作量的扩卡实验](../../examples/training_scaling.yaml)。这组配置在 64、128、256 卡上都保持每步 1,024 个 token。

```powershell
python -m supernode_sim training-scaling examples/training_scaling.yaml -o outputs/training-scaling
```

在[三组预测](../examples/training-scaling/training_scaling.json)中，步时随卡数增加从 37.53 μs 升至 327.08 μs、647.99 μs。查看关键路径上的通信耗时，会发现它也从 28.72 μs 升至 624.66 μs。示例只含预测，提供独立实测数据后才能核对留出点误差。[验证方法与指标](../../skills/supernode-modeling/references/training.md#跨规模训练验证)

## 比较训练任务

同样的 token 数在不同任务中代表的工作量不同。运行下面的脚本，在 `outputs/training-tasks/comparison.json` 比较预训练、SFT、DPO、GRPO 和 PPO，在各自的 `report.md` 查看阶段耗时和显存。

```powershell
python skills/supernode-modeling/scripts/evaluate_training_tasks.py --output outputs/training-tasks
```

例如，对比 `sft` 与 `sft_fewer_labels` 可以看到，减少监督标签后仍需处理完整上下文。比较 DPO 时要确认是否预计算了参考模型的输出。GRPO 和 PPO 按整轮生成、评分和更新计时，当前各角色共用资源池并串行执行，要求 `PP=FSDP=1`。[任务参数与指标口径](../../skills/supernode-modeling/references/training-tasks.md)

## 比较大规模训练方案

[分级训练清单](../../examples/training_fidelity.yaml)比较 10T 和 20T 两种 MoE 模型在 10 万、20 万卡上的步时、模型算力利用率（MFU）和每卡 HBM 需求。

```powershell
python -m supernode_sim training-fidelity examples/training_fidelity.yaml -o outputs/levels
```

默认运行 L0–L4。只关心资源下界和调度开销时，加 `--levels L0 L1`。L0 假设完全重叠，L1 开始调度计算与通信，L2–L4 逐步细化分块、分包、缓存、拥塞和信用流控。大规模示例按代表卡和局部窗口推算整步。需要小规模逐卡事件时，使用上面的 `simulate`。[各级适用范围](../training-fidelity/README.md) · [五级示例报告](../examples/training-fidelity/report.md)

1. 先看 `outputs/levels/cases.csv`，在相同模型、卡数下对比各级预测。评估仿真器本身的运行速度时，另用 `python scripts/benchmark_training_fidelity.py --repeats 11` 复跑[主机耗时测试](../examples/training-fidelity/benchmark.md)。
2. 打开 `outputs/levels/operator_trace.html` 查看[算子占比](../examples/training-fidelity/operator_breakdown.svg)和时间线。也可下载[离线 HTML](../examples/training-fidelity/operator_trace.html)，或在 `chrome://tracing` 中用 **Load** 导入[包含 20 组结果的 Trace](../examples/training-fidelity/timeline.json)。
3. 展开“时间构成”轨道，核对[仅计算、仅通信和重叠的占比](../examples/training-fidelity/step_activity.svg)。逐层模式还需计入空闲时间。查看 L1–L4 的重叠配对或 `step_activity.csv`，确认哪些算子同时执行。[轨道与统计口径](../../skills/supernode-modeling/references/training-fidelity.md#单步算子-trace)

## 定位跨卡等待

**预测单卡延迟如何传到其他卡。** 默认分级训练用压缩阶段图筛选均衡方案。加 `--mgraph` 逐层展开跨卡依赖，先运行基线，再给 [rank 4 的一次专家计算](../../examples/mgraph_training.yaml)增加 28 μs 启动间隙。

```powershell
python -m supernode_sim training-fidelity examples/training_fidelity_operators.yaml --mgraph --levels L1 L2 L3 L4 -o outputs/mgraph-base
python -m supernode_sim training-fidelity examples/training_fidelity_operators.yaml --mgraph examples/mgraph_training.yaml --levels L1 L2 L3 L4 -o outputs/mgraph-slow
```

这组 L1 步时从 301.29 μs 增至 327.34 μs，已有通信覆盖了约 1.95 μs 的延迟。先沿 `mgraph_critical_path.csv` 找到阻塞源，再用 `mgraph_events.csv` 区分等待和通信本身的耗时。[逐层跨卡预测](../../skills/supernode-modeling/references/mgraph.md#逐层跨卡预测)

**回放已有时长的训练图。** 用同一个窗口对比局部优化前后，先在 `summary.json` 看窗口缩短了多少，再从 `critical_path.csv` 和 `timeline.trace.json` 查哪些等待抵消了收益。[MGraph 回放方法](../../skills/supernode-modeling/references/mgraph.md)

```powershell
python skills/supernode-modeling/scripts/run_mgraph.py --trace examples/mgraph_window.yaml --edits examples/mgraph_edits.yaml -o outputs/mgraph-demo
```

**分析多流和共享端口。** 当各卡负载、通信组或链路走向不同时，按[多流训练图联合调度](../../skills/supernode-modeling/references/training-execution.md#可直接运行的示例)搭配资源清单、训练图和[八卡调度配置](../../examples/training_dag_joint.yaml)。该例只展开一个训练块，可用来核查跨机柜端口争用、主机队列和跨卡等待。整步误差与适用范围见[盘古验证说明](../training-fidelity/pangu-schedule-v3.md)。

## 检查通信与算子流水

怀疑通信瓶颈时，先选一个多卡窗口。打开 `outputs/l4-demo/l4_replay/replay.html`，沿逐卡依赖检查到达时间、端口排队和信用阻塞。可参考[八卡单因素对照](../examples/l4-replay/report.md)，每次只改变环序、到达时刻或信用窗口等一项条件。[L4 回放配置](../../skills/supernode-modeling/references/l4-replay.md)

```powershell
python -m supernode_sim training-fidelity examples/training_fidelity_multirank.yaml --levels L4 --l4-replay examples/l4_replay.yaml -o outputs/l4-demo
```

要判断局部变化对整步的影响，运行[按形状建模的算子示例](../../skills/supernode-modeling/references/training-operators.md)。该例按精度和阶段选择 GEMM 参数，分别处理融合注意力和分组专家算子，并保留将窗口结果代入整步之前的 L4 预测。

```powershell
python -m supernode_sim training-fidelity examples/training_fidelity_operators.yaml --l4-replay examples/l4_replay_operators.yaml -o outputs/typed-training
```

只需检查逐跳排队时，可独立运行[包级通信示例](../../skills/supernode-modeling/references/packet-simulation.md)，在 `packet_hops.csv` 查看四跳链路上的传输。若还要比较 GEMM 流水线的单双缓冲，参阅[双卡联合对照](../../skills/supernode-modeling/references/tile-pipeline.md#双卡联合对照)。

```powershell
python -m supernode_sim simulate skills/supernode-modeling/assets/packet-training.synthetic.yaml -o outputs/packet-run
```
