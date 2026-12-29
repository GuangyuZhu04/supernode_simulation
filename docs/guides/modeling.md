# 场景配置与方案搜索

[文档目录](../README.md) · [项目首页](../../README.md) · [运行命令与报告](usage.md)

从[训练](../../examples/demo_training.yaml)或[推理](../../examples/demo_inference.yaml)场景开始。比较方案前先固定模型和工作量，指定允许改变的硬件或并行参数。每次修改后运行 `snmodel validate <场景文件>`。以下命令均从仓库根目录执行。

## 设置模型、负载和网络

| 配置项 | 需要确定的内容 |
| --- | --- |
| `model` | 参数预算或按层定义的模型结构。预算用于粗估，组件显存分析需要张量形状。[导入 Hugging Face 配置](calibration.md) |
| `workload` | 训练的序列长度、微批与梯度累积，或推理的每条输入和输出长度。`batch_size` 按每个外层数据并行副本填写 |
| `hardware` | 卡数、计算速率、显存容量与带宽、超节点内（SU）和超节点间（SO）的互联。共享网卡、显式链路和路由见[硬件拓扑](../../skills/supernode-modeling/references/hardware-topology-fitting.md) |
| `execution` 和 `features` | 并行组、精度和执行策略。可在配置中指定，也可通过 `--features` 加载特性文件 |
| `targets` 和 `sources` | 列出时延或吞吐目标、搜索候选，并标注参数来自假设、公开资料、用户输入还是实测 |

运行 `snmodel schema -o outputs/config.schema.json` 导出[完整场景字段](../../skills/supernode-modeling/references/configuration.md)。有跨域布线要求时，先用[拓扑子 Skill](skill.md#生成网络拓扑)编译硬件片段。大规模多轨 SO 的接线、容量和端口校核见 [UBL 网络案例](../network/ubl-rail-topology.md)。

## 并行与卡间排布

普通布局使用 `[dp, pp, ep, tp]` 排列，Attention 和专家沿用相同的张量并行度。通过 `rank_order` 指定逻辑 rank 到物理卡的映射。

Attention 和路由专家可在同一批 NPU 上分别组网。每个外层 DP 副本的流水段卡数满足 `tp × cp × attention_dp = expert_tp × ep × expert_dp`。普通部署的总卡数为流水段卡数乘 `pp × dp`。例如 8 张卡可以同时支持 Attention TP2、CP2、两个请求副本，以及 MoE EP8、专家 TP1。设定 `expert_tp` 即可选择独立分组，完整算例见 [8 卡共池配置](../../examples/independent_parallel_groups.yaml)。 详见[并行组说明](../../skills/supernode-modeling/references/configuration.md#attention-和专家并行组)。

训练可在 `PP=1、DP=1` 时组合 CP、EP 和 FSDP。通过 `execution.fsdp_domain` 选择 FSDP 或 FSDP2，并独立指定稠密参数和路由专家的分片度或物理组。单独使用标量 `fsdp` 时仍按外层 DP 子组执行。[8 卡训练配置](../../examples/training_cp_ep_fsdp.yaml) · [域与通信口径](../../skills/supernode-modeling/references/training.md#无流水线的-cpep-与-fsdp-训练)

PD 分离使用两个布局相同的独立物理池，DP=PP=1，总卡数为单池卡数的两倍。`prefill_ranks` 和 `decode_ranks` 指定各池的物理编号。

## 比较候选方案

| 命令 | 适用问题 | 比较依据 |
| --- | --- | --- |
| `sweep` | 某些参数变化时，显存或流量怎样变化？ | 按给定字段组合逐一估算或仿真，保留失败诊断 |
| `size-su` | 在卡数和并行候选中，最小可行超节点有多大？ | 先按超节点规模，再按总卡数和耗时排序。训练还报告吞吐最高的可行候选 |
| `feedback` | 固定硬件，哪些推理配置能在时延目标内生成更多 token？ | 先核对显存、首个 token 时延（TTFT）、后续平均间隔（TPOT）和其他目标，再按 Decode 吞吐排序 |
| `feedback --top-k K` | 大网格中哪些推理或训练策略值得优先复核？ | 按解析估计保留前 K 和额外对照。用事件仿真检查推理联合 SLO 或训练步时、MFU 和有效 MFU |
| `training-fidelity --search` | 不同规模的 MoE 集群用哪种 EP、FSDP 与调度方案？ | 按模型和卡数分组搜索，用更高级别的 [MGraph 调度](../../skills/supernode-modeling/references/training-feedback.md) 复核 |
| `smart-sharding` | 每个激活、权重沿哪些网格轴切分？ | 反向动态规划筛选张量布局，可选代表卡复核和[多设计点比较](../../skills/supernode-modeling/references/smart-sharding.md) |

```bash
snmodel sweep examples/training_10t_fp8.yaml --axes examples/sweep_precision.yaml --mode estimate -o outputs/precision-sweep
snmodel sweep examples/inference_10t.yaml --axes examples/sweep_active_params.yaml --mode estimate -o outputs/active-sweep
snmodel size-su examples/demo_inference.yaml --mode both -o outputs/su-search
snmodel feedback examples/demo_inference.yaml --search examples/feedback_inference.yaml -o outputs/demo-feedback
```

`size-su` 从 `targets` 读取 `candidate_npu_counts`、`candidate_su_sizes` 和 `parallel_candidates`。多域搜索需给出 `total_npus` 或 `max_total_npus`。省略并行候选时，普通模式保留 TP、PP、EP 和 FSDP，按总卡数推导 DP。PD 分离固定 DP 和 PP 为 1，按两个池的总卡数校验原物理映射。

结果仅适用于指定的候选集合与调度策略。超过 `max_candidates` 需要缩小搜索范围或调整上限。三个命令都可添加 `--workers 4` 用四个进程并行评估，默认单进程。大图的每个进程会独占内存，参见[仿真器运行性能与资源](../../skills/supernode-modeling/references/resource-usage.md)。

### 复核八卡排布结果

[首页案例](../../README.md#案例展示)的两个超节点各有 4 张卡。全局批量固定为 8 条序列，每条 32 个 token。模型、总卡数、网络速率和每步工作量保持不变。

```bash
snmodel size-su examples/training_overlap_qos.yaml --mode multi -o outputs/layouts
```

打开 `outputs/layouts/result.json`，从 `searches.multi.candidates` 的四个候选中选出 `parallelism.dp_domain_size = 4` 的两项。在各项的 `result.metrics.training_communication.by_class` 中，查看 `dp` 和 `pp` 的 `physical_bytes_by_domain`。

| 排布 `placement` | 跨超节点的 DP 域数 | DP 同步的 SO 逐跳字节 | 流水线的 SO 逐跳字节 |
| --- | ---: | ---: | ---: |
| `model_parallel_first` | 2 | 4,076,544 | 0 |
| `dp_domain_first` | 0 | 0 | 262,144 |

表中按流量经过的各跳累计字节。两种排布的梯度同步载荷相同，都是 1,019,136 字节。第二种排布让同一数据并行组在超节点内同步，跨节点链路只需传输流水线阶段间的数据。用 `step_time_s` 和 `throughput_tokens_s` 核对步时与吞吐量。可进一步查看[通信重叠、容量与排布](../../skills/supernode-modeling/references/training.md#通信重叠容量与排布)。

### 按推理时延目标搜索

也可直接设置首个 token 时延上限 1 秒和后续平均间隔上限 50 毫秒。

```powershell
python -m supernode_sim feedback examples/demo_inference.yaml --ttft-s 1 --tpop-s 0.05 --prefill-lengths 32 64 128 --decode-batch-sizes 1 2 4 8 --output-length 4 -o outputs/demo-feedback
```

`--tpop-s` 是 `--tpot-s` 的别名，两者单位均为秒。搜索会联合评估 TP、SP、EP、输入长度和批量。示例原始输出长度不一致，需指定统一的 `--output-length`，取值至少为 2。

Decode 吞吐为所有请求在首个 token 之后生成的 token 数，除以最早首个 token 到最晚末个 token 的时间窗。它与整次执行的输出吞吐有不同的分母。检查候选 CSV、失败诊断和 Pareto 边界，有解时可以复跑 `best.config.json`。参见 [Feedback 输入与结果](../../skills/supernode-modeling/references/feedback.md)。

## 精度与可选加速特性

权重、计算、梯度、主权重、优化器状态、KV、权重传输、激活和通信的精度可分别设置。FP8 激活通信采用共享静态 scale 假设，权重和 KV 的 scale 以及卸载元数据另计。

```bash
snmodel estimate examples/training_10t_fp8.yaml -o outputs/10t-fp8
snmodel estimate examples/training_10t_fp16.yaml -o outputs/10t-fp16
snmodel simulate examples/inference_10t.yaml -o outputs/10t-inference
```

10T 容量示例使用假设的 2 或 4 TB 单卡 HBM 和 64 TB 主机内存，目的是用少量 rank 核对总容量。FP8 与 FP16 权重的逻辑容量分别为 10 和 20 TB，加上 FP16 梯度、FP32 主权重和 Adam 状态后为 150 和 160 TB。[训练状态核算](../../skills/supernode-modeling/references/training.md#10t-fp8fp16-交叉检查)说明了卸载与回传的额外流量。

用以下合成场景分别检查训练特性、注意力、投机解码、算子融合和 PD 分离。

```bash
snmodel list-features
snmodel simulate examples/features/synthetic-training.yaml -o outputs/features/training
snmodel simulate examples/features/synthetic-attention-base.yaml --features examples/features/synthetic-attention-features.yaml -o outputs/features/attention
snmodel simulate examples/features/synthetic-dspark.yaml -o outputs/features/dspark
snmodel simulate examples/features/synthetic-megakernel.yaml -o outputs/features/megakernel
snmodel simulate examples/features/synthetic-pd.yaml -o outputs/features/pd
```

查看 `model_metadata.feature_plan` 核对实际启用的策略和限制。卸载会增加搬运，激活检查点会引入重算，投机解码还需要支付草稿和验证成本。算子融合的收益取决于具体内核和访存约束。支持的组合、计时边界和配置冲突规则见[加速特性参考](../../skills/supernode-modeling/references/features.md)。

## 按仿真时间调整带宽

在硬件配置的 `bandwidth_schedules` 中填写资源 ID 和按时间递增的 `[秒, 有效字节/秒]`。例如下面的配置让共享出口在第 4 ms 降至 5 GB/s，在第 8 ms 恢复至 10 GB/s。首次变更前使用资源的初始有效带宽，最后一次变更持续到仿真结束。资源 ID 可在仿真输出的 `resources.csv` 中查看。

```yaml
hardware:
  bandwidth_schedules:
    "shared:egress": [[0.004, 5000000000], [0.008, 10000000000]]
```

带宽使用十进制 B/s，数值已经包含链路效率。资源利用率等于已完成工作量除以该资源在整个模拟窗口可提供的累计服务量。流式推理跨层沿用同一时钟，独立 decode 实验从自身的零时刻开始。Serving 以首个请求到达为零时刻，所有后续批次沿用该时间表。当一次传输的瓶颈中途切换时，延迟报告把其独占服务时间归入主导时长最长的瓶颈域。

两条物理支路经过同一个出口时，在两条 `explicit_links` 上设置相同的 `shared_group: egress`。在仓库根目录运行 `python -m examples.bandwidth_overlap`，可复现 100 MB 传输中途变速，以及两笔 50 MB 传输与独立计算重叠的四组对照。示例分别输出通信完成和整个任务完成的时刻。[可运行示例](../../examples/bandwidth_overlap.py)

## 解释结果时的限制

- 参数预算按输入值计算，结构化模型从张量形状推导。稠密参数在 EP 间复制，专家参数按 EP 划分，默认按均匀路由估算专家负载。
- 普通流水线训练使用非交错 1F1B，预取、重分片、同步与检查点策略会改变事件依赖。固定批次推理允许变长输入，已完成的序列退出 Decode。请求排队使用单独的 [`serve` 模式](usage.md#推理与请求服务)。
- 普通事件模拟按 Roofline 和归一化 max-min 分配共享资源。缓存工作集和访问量无法直接确定最优缓存容量。原生[包级仿真](../../skills/supernode-modeling/references/packet-simulation.md)按固定路径逐跳排队，[分级训练](../training-fidelity/README.md)另有局部拥塞和流控模型。
- 投机推理需显式提供草稿模型或性能数据和接受数量。PD 分离要求同布局的独立池，当前不模拟异构池重分片和在线双池排队。实机预测需要[校准和独立验证](calibration.md)。
