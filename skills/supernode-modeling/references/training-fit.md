# 训练 Trace 对照与校准

先确定要验证的结论。选型看未参与校准的慢卡步时，通信优化看同一步、同一 rank 的暴露与关键配对。若两者的误差方向相反，分别报告。

## 先按输入选入口

| 现有证据 | 做法 | 结论边界 |
|---|---|---|
| 只有训练配置和并行度 | 用 [training-fidelity](training-fidelity.md) 保留 L0 下界与 L1–L4 的未校准结果 | 重复层等价阶段无法还原 HCCL 下发顺序 |
| TorchTitan 采集目录、step 标记与设备 Trace | 仓库内按 [Ascend 采集工具](../../../ascend950_titan/README.md) 调用 `tools/trace_fit.py`，确认时间单位、设备分类、慢卡和留出步 | 不把主机发起和设备执行叠加。未分类区间不能直接填成 msprof Free |
| 单卡单步 HCCL 与计算操作窗 | 归一化后用下文脚本求并集、并发度和分流量配对 | 可检验哪些操作同时运行。带宽分配需要流经路径、资源容量和工作量 |
| 已知流、依赖、载荷和共享资源 | 用下文 DAG 回放，同时导出资源利用率计数器 | 结果取决于输入依赖、资源和调度策略。单卡模型不能预测各 rank 的到达偏差 |
| 只有汇总表 | 按下文摘要格式比较能对齐的指标。没有配对数据就不评配对误差 | 单步内求并集，按步对齐后再聚合。分项中位数之和通常不等于总时长中位数 |

## 复跑一个双路径合成窗口

在仓库根目录使用 Python 3.11+。脚本复用 [replay](../../../supernode_sim/fidelity_contention.py)，无需 CANN 或训练数据。

```powershell
$skill = "skills/supernode-modeling"
python "$skill/scripts/evaluate_training_contention.py" "$skill/assets/training-contention.synthetic.json" -o outputs/fit/demo.json --trace-output outputs/fit/demo.trace.json
```

[样例](../assets/training-contention.synthetic.json)中的专家 RS 同时走 local 和 remote，专家 AG 等待 1 ms 后开始使用 remote。另有 CP 交换和本地计算。打开 `cases.model` 可核对峰值并发 3，外部多流窗口 5 ms，remote 共享 4 ms，且共享期间一直饱和。`saturated_ms` 为总饱和时间 5.333 ms，包含独占满载的 1.333 ms，`shared_saturated_ms` 只计共享且饱和的 4 ms。双路径只记一个逻辑 RS。Chrome/Perfetto 中 `Resource utilization` 是各资源的使用比例。

### 依赖图字段

- `source` 写来源、边界与假设。`capacities` 将资源名映射到每秒容量，`network_resources` 列出作为传输路径统计的资源。共享 HBM、端点注入也可列入容量，若要单看链路就不把它们放入路径列表。
- `events[]` 使用唯一整数 `id`、字符串 `stream`、前驱 id 列表 `deps`、非负 `startup_s`、可跨运行匹配的 `name` 与 `kind`。类别为 `compute`、`hccl`、`ep` 或 `wait`。EP 仅在核内不可单观测时按计算口径处理，单独下发的 EP collective 属于 hccl。纯等待用正启动时间和空 `legs`。
- 每条并行分支有正的独占下界 `duration_s` 和 `work`。同一资源在需求和容量中使用相同单位，例子用 B 和 B/s。对接已有包级服务、信用限制与 HBM 流量见[分支计费](training-fidelity.md#多流通信与带宽竞争)。依赖起点、同流顺序和预取深度应来自实际实现。仅操作名称相同不能证明使用同一条物理路径。
- `resources` 记录各资源需求合计、峰值占用、多个逻辑操作共享时长及其中的饱和时长。`network` 对指定路径取时间并集。单次操作的两个分支同时占用同一资源只计一个操作。`resource_bound_legs` 统计至少一种资源的独占需求超过给定时间下界的分支数。保持输入工作量，按更长的下界回放。若实测时长违反该下界，核对字节口径和速率，别用时长反向截断需求。
- 导出轨迹的 `queue_us`、`startup_us`、`solo_us`、`slowdown_us` 分别为就绪后同流排队、启动与固定等待、包含启动的独占时长、调度时长超出独占的部分。资源间存在耦合。评估步时损失要固定输入分别运行有无共享的对照，不能直接相加每个流的增时。

## 对照实测和上一轮基线

```powershell
python "$skill/scripts/evaluate_training_contention.py" outputs/fit/demo.trace.json --reference observed.json --baseline previous.json --pair expert_rs expert_ag --pair expert_ag cp_a2a -o outputs/fit/comparison.json
```

上面的 `observed.json` 和 `previous.json` 分别替换为同口径的验证数据和基线。主输入、参考和基线均可用下列格式。只要统计时，省略比较参数。脚本计算差值，不训练拟合系数。重新读取 Trace 时只分析操作窗，资源统计见直接回放 DAG 的报告。每个方案的 `selected_ms` 按输出中去重排序后的 `selected_pairs` 对齐。

1. **前述依赖图**。只有主输入是图时才可指定 `--trace-output`。原生分级汇总 Trace 缺少逻辑流映射，不能直接当作依赖图。
2. **Chrome JSON**。一个 `traceEvents` 数组，单个 pid、同一 rank、同一训练步，时间为相对微秒。仅取 `ph=X`、`cat` 精确等于 `training.compute`、`training.hccl`、`training.ep` 或 `training.wait` 的完整窗口。`tid` 区分流，`name` 标识归一化算子族，`ts` 和 `dur` 为起点和正时长。至少有计算与外部通信各一项。过滤前后核对覆盖范围。同一 tid 不能有重叠切片。保留一条逻辑 collective，去掉重复的父子记录、各跳和分支。按实验、rank、step 和 opId 去重。不同步的 P2P 收发按实际流保留，不自动复制接收或重复计算字节。
3. **已对齐的单步摘要**。下例仅演示结构，时间均为毫秒。缺失配对不能推断为零。只有已观测的零交叠才能显式填 0。

```json
{
  "source": "synthetic reference, one rank and one step",
  "activity_ms": {
    "device": 8, "compute": 6, "communication": 7, "overlap": 5,
    "exposed": 2, "multi": 4, "multi_exposed": 1
  },
  "pairs": [
    {"a": "expert_rs", "b": "expert_ag", "overlap_ms": 3},
    {"a": "expert_ag", "b": "cp_a2a", "overlap_ms": 1}
  ]
}
```

**计时边界。** 以半开区间求并集。设备活动 `device = compute + exposed`，外部通信 `communication = overlap + exposed`。整步首尾之间无上述活动的区间另记 `unclassified_ms`，不填进通信。`multi` 是至少两条外部通信同时活跃的总时长，`multi_exposed` 是其中无计算覆盖的部分。和路径实际共享时间的差可能源于启动等待、核内 EP 或使用不同资源。没有资源数据时脚本不推断拥塞。

**评分。** 选定独立运行或完整配置留出，冻结参考边界、工作量、实现、参数和待评估配对。对新模型和基线重复使用相同的 `--pair`。按族分别求活跃时间并集后取交集，多路窗口可进入多组，不能跨行相加。`error_ms` 为预测减参考。`pair_mae_ms` 对指定的不同配对等权，只有同时提供参考和配对时才计算。没有出现在轨迹中的族视为缺失，不能偷偷缩小分母。同负载重测可把上次实测作为朴素基线。若训练、验证来自同一组或都用于选择结构，标为回测或跨次核对。

## 拟合时优先检查什么

1. 对齐序列分段、重算位置、共享或稀疏参数、梯度累积、稠密和专家分片组。按操作核实 dtype、count、载荷方向和实际端点字节。保留原始配置与运行环境。
2. 分开列出原预测、只改机制、再加分项校准、朴素基线与实测。慢卡 wall 用同一步各 rank 的最大值，再在步骤间统计。设备计算、外部通信、二者重叠、暴露和空档按同一张卡同一步计算。
3. 优化器用实际本卡更新量、调用次数、实现和精度单独校准。串行更新可用 `新服务 − 已计服务` 做增量。有并发或依赖改变时重新调度。不要把 AdamW 等效带宽写成全局 HBM，也不要把向量核累计时长再叠加到已覆盖的计算。
4. 比较同载荷单流与多流时，固定组、算法、阶段、精度、大小和窗口完整性，报告样本数。没有跨 rank 到达时间与端口计数时，保留单路长尾、屏障及主机等待的其他解释。仅凭时间相交，无法断定带宽竞争或 QoS 改动造成了时延变化。

<!-- provenance: supernode-modeling/v1/6c3e21da654459fba8fd4376ef3bca7f -->
