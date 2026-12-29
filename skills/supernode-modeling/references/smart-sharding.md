# 逐张量分片搜索与事件复核

用户希望在显存预算内给每个激活和权重选分片时，运行 `smart-sharding`。只说“反向寻优”时默认用 [feedback](feedback.md)。已有原生训练场景或十万卡分级清单时，用[训练反向寻优](training-feedback.md)核对 PP、MoE、FSDP 和物理网络。

从末块向前做动态规划的方法参考 MIT、Google DeepMind 和 Google 的 [SMART-Sharding 第 2、3 节](https://arxiv.org/html/2612.02689v1)。本实现把局部元素量、计算量、通信原语和网格轴编成可重复代入的公式。前反向联合初筛和有限窗口事件复核是本仓库的扩展。论文中的 TPU 收益不能外推给本例。

## 运行与复算

从项目根目录运行[合成残差块](../../../examples/smart_sharding.yaml)。示例只有两个投影和一次残差相加，层输入 `x` 同时供首块和末块使用。

```powershell
python -m supernode_sim smart-sharding examples/smart_sharding.yaml -o outputs/smart-sharding-demo
python -m supernode_sim smart-sharding outputs/smart-sharding-demo/best.plan.json -o outputs/smart-sharding-replay
```

先看 `report.md` 的轴分配和逐块代价。首条命令枚举每个块的局部组合，输出 `result.json` 和包含默认值的 `config.resolved.json`。存在可行解才输出 `best.plan.json`，它用 `allowed_layouts` 固定全部张量。第二条命令在新目录中复算，每个块只有一行代价。核对两个 `result.json` 中的 `best`，包括 `layouts`、`resident_bytes`、`block_s`、`gather_s` 和 `time_s`。此清单供 `smart-sharding` 读取，不能交给 `simulate`。

本例每卡预算 4,000,000,000 B，含固定占用 2,000,000,000 B。按 12 层留存状态计，选中方案每卡常驻 3,763,704,832 B。单层前向预测为 116.63 µs。输入在 X 上切 B、在 Y 上切 D。中间激活在 X、Y 上一起切 F，末端再回到输入布局。这是合成代价模型的结果。

## 从解析推荐到完整块图复核

仅有前向清单时，默认保留原有单层前向解析搜索。需要检验预取窗口、反向计算和临时缓冲区时，使用以下命令。

```powershell
python -m supernode_sim smart-sharding examples/smart_sharding.yaml --top-k 4 -o outputs/tensor-replay
python -m supernode_sim smart-sharding examples/smart_sharding.yaml --top-k 4 --joint-search -o outputs/tensor-joint
python -m supernode_sim smart-sharding examples/smart_sharding_prefetch.yaml -o outputs/prefetch
python -m supernode_sim smart-sharding outputs/prefetch/best.plan.json -o outputs/prefetch-check
```

1. **初筛**。默认解析前向。启用 `--joint-search` 时，按同一布局推导输入梯度与权重梯度收缩，计入梯度通信、分支相加、必要重算和本地优化器。用 `analytical_scope` 区分单层前向和单层训练。相同活跃布局下，仅有一个更好的后缀仍可能需要保留当前方案。只有找到 K 条在显存、计算通信时间和预取时间上都不更差的不同路径，才可按支配关系剪去它。
2. **补充候选**。解析前 K 项之外，优先补入一个未覆盖的层输入布局，输入已固定则尝试更省常驻量的路径。再对比可用的简单模板和用户指定的基线，按完整张量布局去重。表中 `top_1` 等名称表示解析排名，`diverse` 是额外候选，`template_*` 和 `baseline_*` 是对照。
3. **复核**。按真实张量分片建立均衡代表卡的事件图。顺序执行块内数据依赖，权重可提前发起。计算与收发共享 HBM，通信遵守轴带宽和可选的物理共享限额。显存逐事件分配释放，包含预取权重、激活聚合、部分和、反向激活梯度和临时重算结果。训练按本图全部重复层的一次前向、反向和一次本地更新计时，前向模式只执行全部重复层的前向。
4. **解释结果**。从 `candidates.csv` 看排名变化和失败原因。用 `verified.duration_s`、`peak_hbm_bytes` 和 `phase_s` 报告最终选择。用 `best.time_s` 和 `resident_bytes` 解释解析初筛。核对 `replay.json` 中的通信量和显存轨迹。时间以秒存储。若只有常驻量合格而所有入选项都复核失败，返回 `no_verified_candidate`，不能断言其他方案均不可行。

[预取示例](../../../examples/smart_sharding_prefetch.yaml)保留两个指定布局。输入沿 D 切分时投影前需要聚合激活，沿 B 切分时可以转为聚合权重。比较同一布局下 `overlap_sensitivity_s` 的 `ideal`、`local`、`serial`，再改 `verification.prefetch_distance` 复算实际窗口。查看 `verified.communication.wire_bytes_by_role` 中各类通信全程单卡发送字节，以及 `overlap_fraction` 的权重聚合与计算核时间交集占比。权重聚合取区间并集，不重复累加同时运行的传输。不要把固定布局的敏感性比较当成每种假设下的重新寻优。

## 复用公式比较多个设计点

```powershell
python -m supernode_sim smart-sharding examples/smart_sharding.yaml --top-k 4 --designs examples/smart_sharding_designs.yaml -o outputs/sharding-designs
```

[设计点文件](../../../examples/smart_sharding_designs.yaml)的 `points` 按名称给出相对基础清单的覆盖值，空映射表示基准。相同算子、维度名、轴集合与布局复用结构公式，尺寸、轴长、速率和容量逐点代入，重新判断整除和显存条件并独立排序。用 `formulas_compiled` 和 `formulas_reused` 检查本次进程内的复用。不会跨点沿用某个数值时延。每个 `point-*` 目录可单独复跑。不同尺寸、层数、卡数、精度或计时目标分组比较，不跨负载选冠军。

## 准备清单

| 字段 | 约定 |
| --- | --- |
| `mesh` | 每个轴给 `size`、有效单向 `bandwidth_Bps` 和可选每轮 `latency_s`。轴长至少 2，大小为 1 的轴省略。各轴大小之积为卡数。多个轴切同一维时按清单顺序从外到内编号 |
| `flops_s`、`hbm_Bps` | 单卡有效计算和 HBM 速率。按实现选择适用的精度和利用率，带宽单位为字节每秒 |
| `capacity_bytes`、`fixed_bytes` | 单卡常驻预算和固定占用。后者默认 0，可为未建模的缓冲区、运行时等预留容量 |
| `layers` | 采用同一方案的重复层数，默认 1。仅用于常驻量，优化目标仍是单层前向时间 |
| `activation_bytes`、`weight_bytes`、`state_bytes_per_weight` | 每个激活和权重元素的字节数默认均为 2。必须显式给出每个权重元素额外常驻的梯度、主权重、优化器状态总字节，与其权重一起分片 |
| `dimensions`、`input` | 维度名到正整数长度的映射，以及唯一层输入的 `name`、`dims`。名称用字母、数字或下划线，首字符不能是数字 |
| `blocks` | 按前向拓扑顺序列出。每块以 `name` 命名输出，`dims` 为输出维度，`inputs` 引用先前的激活。各输出和层输入都须参与最终结果 |
| `prefetch`、`tie_io` | 默认均为 true。前者也可设为 `ideal`、`local`、`serial` 或 false，含义见下文。后者要求首尾形状、布局相同。只有单层时才可解除首尾约束 |
| `verification.top_k`、`mode`、`joint_search` | 加入 verification 时必须给正整数 K。CLI 的 `--top-k` 可创建或覆盖它。默认模式为 `training`，可选 `forward`。联合初筛只用于训练复核 |
| `verification.include_baseline`、`diverse`、`baselines` | 前两项默认开启。自动对比全复制、激活第一维切分、输出末维切分模板，取符合约束的解析最快者。额外基线须按名称给所有张量的布局，格式见预取示例，且需符合允许的布局及首尾约束 |
| `verification.gradient_bytes`、`optimizer_flops_per_weight`、`peak_flops_s` | 默认为每元素 2 B 梯度、每个本地权重元素 14 FLOP 更新。训练状态必须覆盖梯度。给出硬件峰值后才报告图内有效 FLOPs 的 MFU |
| `verification.prefetch_distance`、`weight_priority`、`max_events` | 预取距离按有序操作计，默认 1，0 表示前一操作完成才发起。网络争用时权重传输的相对份额默认 1。每个方案最多 200,000 个事件，超限报错 |
| `verification.axis_fabric`、`shared_bandwidth_Bps` | 可将多个轴映射到同一带宽池。每个传输同时占用该轴及其带宽池。不指定时每个轴独立 |
| `allowed_layouts` | 可选。按激活名或 `块名.weight` 限制允许的布局。每项为轴到维度的映射，省略的轴复制，空映射表示全复制。未列出的张量尝试所有可整除布局 |
| `max_rows`、`max_transitions` | 默认最多构建 100,000 行局部代价，检查 2,000,000 次状态转移。超限报错。缩小允许的布局集合后再跑，并披露范围变化 |

默认块 `op: einsum` 接受一个激活和块私有的 `weight` 维度列表，或两个不同的激活。两个操作数共享且输出中省略的维度参与求和，其余维度保留。至少有一个收缩维。残差相加用 `op: add`，两个输入及输出形状相同。每块默认留存输出。设置 `retain: false` 后，训练复核在求导需要该输出时重算，多个读者复用同一重算结果。

固定部分分片做对照时，可在示例清单加入以下限制。希望比较全复制基线时，先核对预算能否容纳所有状态。

```yaml
allowed_layouts:
  x: [{X: B, Y: D}]
  up.weight: [{X: F, Y: F}, {X: F, Y: D}]
```

## 代价、剪枝与限制

- 每个轴对每个张量独立选择复制或切分一个维度。同维的轴大小乘积必须整除维度长度。每个块预先为合法输入、权重和输出布局组合计算代价，搜索过程中复用。只有跨块仍会被读取的张量需要携带布局，残差分支的多个读者共用同一份布局。
- 两个操作数沿同一收缩维切分时，输出在该轴复制就用 AllReduce，输出在该轴单独切一个维度就用 ReduceScatter。其他不匹配的分片按 AllGather 后本地切片估算，包括目标维存在多轴嵌套切分的情形。各轴采用环形通信模型，未搜索任意集合通信算法和物理路由。
- 每块取计算、HBM 和各轴通信时间的最大值。true 或 `ideal` 单列权重 AllGather，目标为 `max(Σ块时间, Σ权重预取时间)`。`local` 对每个操作先取两者最大值再求和。`serial` 将两者相加。false 保留旧规则，先把权重通信加入同轴通信，再取 Roofline 最大值。复核的预取距离独立于这些初筛假设。
- 输入和固定占用只计一次，每层另计本地权重、训练状态和留存输出。反向搜索为同一状态保留常驻字节、累计块时间和累计预取时间的 Pareto 前沿。若当前占用加上其余块最少常驻量已超过上限，立即舍弃。只有三项都不更差的方案才可替代已有方案。
- 完整空间的最优性限于声明的布局和解析代价表。事件复核只比较送入的候选。代表卡假定均匀分片和同步参与，未模拟真实路由倾斜、跨流水段空泡、物理逐跳争用或故障。需要这些能力时用[原生训练搜索](training-feedback.md)校验实际可表达的布局。任意逐张量方案不能直接换算成一组全局 TP/EP 参数。

<!-- provenance: supernode-modeling/v1/3cefdbb77f4f5790a48b8f4cf0b8dbcf -->
