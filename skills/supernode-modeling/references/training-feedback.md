# 训练反向寻优与全量核对

先看用户给的输入。只有推理 SLO 时，沿用默认的 [feedback](feedback.md)。原生训练场景、分级训练清单和逐张量图使用不同的复核入口。

| 输入 | 初筛 | 最终排序 |
| --- | --- | --- |
| 原生场景含 `workload.scenario: training` | `feedback --top-k K`，按代表阶段估算或完整图的资源下界初筛 | 完整原生训练仿真。支持平均步时、MFU、有故障日历时的有效 MFU |
| 含 `models`、`cards` 和 `schedule` 的大规模 MoE 分级清单 | `training-fidelity --search`，按模型和卡数分别用 L0 或 L1 初筛 | 指定一个更细级别，用 MGraph 复核，比较步时或 MFU |
| 含 `mesh`、`dimensions`、`blocks` 的张量清单 | [smart-sharding](smart-sharding.md) 按活跃张量反向动态规划 | 均衡代表卡的事件仿真。可选前反向联合初筛 |

## 原生训练

用同一张[八卡训练图](../../../examples/training_overlap_qos.yaml)比较分片、预取和梯度重叠。原生训练搜索需要明确给出 `top_k`，可写在[搜索文件](../../../examples/feedback_training.yaml)中。命令行同名选项覆盖文件值。

```powershell
python -m supernode_sim feedback examples/training_overlap_qos.yaml --search examples/feedback_training.yaml -o outputs/train-shortlist
python -m supernode_sim feedback examples/training_overlap_qos.yaml --search examples/feedback_training.yaml --screening graph --audit -o outputs/train-audit
python -m supernode_sim simulate outputs/train-shortlist/best.config.json -o outputs/train-replay
```

结构化 MoE 可在同一批卡上独立组合 Attention TP/CP 和 Expert TP/EP。对已有 FSDP 分组的图，每个候选还须通过物理分片归属检查。显式成员保持原样，不能为了增加可行数而改组。

```powershell
python -m supernode_sim feedback examples/training_cp_ep_fsdp.yaml --search examples/feedback_training_moe.yaml --audit -o outputs/moe-audit
python -m supernode_sim feedback examples/training_reliability_experts.yaml --layout-search independent --top-k 2 --objective effective_mfu -o outputs/recovery-search
```

| 搜索字段 | 约定 |
| --- | --- |
| `top_k`、`include_baseline`、`diverse` | 保留解析前 K 项，后两项默认开启。另保留原策略和至多一个显存或布局不同的候选。重合项目只验证一次。K 不包含额外对照 |
| `screening` | 默认 `roofline`，按最忙代表阶段、均衡专家负载、分片权重和 AG/RS、梯度同步及可重叠窗口估算。显式 FSDP 分组按实际 SU 边界选带宽。未模拟详细争用、精确路由偏斜、分段校准与故障。选择 `graph` 则逐候选完整编图，计入算子形状、物理路径、依赖和资源下界，内存开销更高。两者都只用估计值确定复核顺序 |
| `objective` | 默认最小化 `step_time_s`，也可最大化 `mfu` 或 `effective_mfu`。后两种仍以步时初筛，最终由训练账本和实际故障日历排序 |
| `layout_search` | `configured` 沿用场景分组约束。结构化 MoE 可选 `independent` 重新推导内层注意力和专家副本数。详见[独立分组](feedback.md#独立组合注意力和专家布局) |
| `tp_sizes`、`ep_sizes`、`cp_sizes`、`expert_tp_sizes` | 前两个缺省按池宽度枚举。后两个限独立模式，省略时沿用场景 CP 和显式专家 TP，后者未填则取 1 |
| `dp_sizes`、`pp_sizes` | 不填时固定场景 DP、PP。给定多个外层 DP 时，保持每卡微批和全局 batch，重新推导累积轮数。不能整除的布局保留原因 |
| `fsdp_sizes` | 用于标量 FSDP。已配置 `fsdp_domain` 的场景使用下行的两个独立维度 |
| `dense_fsdp_sizes`、`expert_fsdp_sizes` | 针对稠密和路由权重分别给定分片度。保持显式组成员和实现。与标量搜索互斥 |
| `prefetch_layers`、`overlap_gradient_sync`、`reshard_after_forward`、`activation_checkpointing` | 取值均为列表。预取深度为非负整数，其余使用真正的布尔值。省略时各自保持原值 |
| `max_candidates`、`audit` | 候选上限默认来自场景。计入范围外的额外基线。超限在仿真前报错。启用 `audit` 还将复核所有剩余合法候选 |

优先使用场景 `targets.training_global_batch_size`，否则由原始 `batch_size × dp × gradient_accumulation` 确定每步样本数。保持序列、精度、硬件、物理放置和 QoS 不变。若基线位于用户声明范围外，`reference_only` 为真，只作对照。检查 `training_tokens` 和 `model_forward_backward_flops` 可识别模型有效工作量的变化。

对每个送入仿真的候选，核对 `metrics.step_time_s`、`peak_hbm_bytes`、`training_communication.by_class`、`physical_bytes_by_domain` 和 `rank_time_s`。这些数据来自完整的 `simulate`。按卡累加的空闲时间包含流水线填充排空和其他等待，不能全部归到 PP。有效 MFU 使用健康步 MFU 乘以 `effective_training_fraction_p50`。只有配置了 `workload.training.pretrain.reliability` 才能选它，报告时同时看完成数、未完成和不可恢复试验数。[故障与恢复](training-reliability.md)

## 十万卡规模的分级搜索

[示例](../../../examples/feedback_fidelity.yaml)遍历 EP、FSDP、排卡方式和预取层数。固定每卡长度、总序列长度、硬件与重叠效率。每个模型和卡数组单独排名，不把弱扩展后的不同总负载放到一起比较。

```powershell
python -m supernode_sim training-fidelity examples/training_fidelity.yaml --search examples/feedback_fidelity.yaml --levels L2 --mgraph -o outputs/fleet-search
python -m supernode_sim training-fidelity examples/training_fidelity.yaml --search examples/feedback_fidelity.yaml --levels L4 --mgraph --audit -o outputs/fleet-audit
python -m supernode_sim training-fidelity outputs/fleet-search/group-000.best.json --levels L2 -o outputs/fleet-replay
```

- 搜索文件的 `screening` 默认 L0，也可填 L1。用 `--levels` 指定一个更高级别，默认 L1。省略 `--mgraph` 用有界阶段调度，显式添加则按逐层跨卡依赖调度。可用匹配的 Ascend 或算子 profile。仿真只复用相同的网络探针，每个布局独立绑定依赖。已导出的配置含本次 MGraph 设置。
- 支持 `ep_sizes`、`fsdp_sizes`、`su_sizes`、`mappings`、`prefetch_layers`、`attention_tiles` 和 `moe_chunks`。所有轴都是列表，省略时沿用原值。每个 SU 大小都需要匹配的 `hardware.su_rtt_us`。映射可选 `contiguous_ep` 或 `striped_ep`。改变形状后需要重新校验采集报告。窗口级 L4 replay 留到选定布局后再绑定。
- `objective` 为 `step_time_s` 或 `mfu`。每组单独取 `top_k`，再按 `include_baseline`、`diverse` 补入保护候选。所有组合计上限默认 256。容量使用分级引擎各级共享的 HBM、DDR 清单，实际动态峰值需用可表达的原生训练图另查。
- 示例包含 10T、20T 两个合成模型及 10 万、20 万两档卡数。192 项中 80 项分组无效，8 项超出容量，104 项通过初检。K=3 时每组送 5 项复核。此例在全局 MGraph L2 和 L4 的全量对照中均命中各组最快候选。减少的是复核次数，不能据此推断硬件性能增益或其他模型的命中率。

## 核对名单与失败原因

`result.json` 记录逐项状态，分级搜索在 `groups[]` 内记录。完整搜索用 `config.resolved.json` 和 `--search search.resolved.json` 复跑。分级搜索还要给相同复核级别。保留原目录，另选输出目录。

`screened_out` 只表示未送入事件仿真。`search_complete=false` 时只报告已复核范围内的推荐。加 `--audit` 后，核对 `audit.shortlist_best_id`、`grid_best_id`、`extra_checks` 和 `relative_gap`。差距为两个目标值之差的绝对值除以全量最优值的绝对值。若初筛无可行解或全量复核有错误，差距留空。需要改善命中时，先检查遗漏方案的分组与瓶颈，再扩大 K 或切换初筛方式，不要放宽显存或服务目标。

<!-- provenance: supernode-modeling/v1/934d9ab53a21504fb68d6ded3a6d2ab5 -->
