# 03　训练多级仿真实现方案

[01 整体架构](01-overview.md)　·　[02 训练多级架构](02-training-fidelity.md)　·　**实现方案**　·　[04 设计原理](04-design-rationale.md)　·　[05 TorchTitan 训练流程](05-torchtitan.md)

本篇说明当前代码如何从一份清单得到步时，以及如何复跑、核验和扩展。公式描述规则 MoE 默认路径，可选算子和校准路径单列。时间统一用秒，带宽用 B/s，容量和载荷用 B，逐跳流量用 B·跳。算力是 FLOP/s，矩阵乘加按两次运算计。

## 1. 调用链和输入契约

从 [cli.py](../../supernode_sim/cli.py) 的 `training-fidelity` 分支进入 [training_fidelity.py](../../supernode_sim/training_fidelity.py)。下面是调用结构，括号内是分支条件。

```text
run_training_fidelity
├─ load_fidelity_study → FidelityStudy.layout → 可选 load_captures
├─ run_case                            每个模型 × 卡数 × 所选级别
│  ├─ resolve_rates → Model.inventory → Bucket.workload
│  ├─ healthy                          预留 HBM、生成工作量和通信族
│  │  ├─ aggregate_only                L0 取独立资源下界
│  │  └─ operators / transfers         L1 基线或按需调用 _Probes
│  │     └─ training_scheduler → bounded_timing 或 TrainingPlan.run → schedule
│  ├─ 可选形状明细、MFU 口径和采样统计
│  ├─ 可选 reconcile_traffic、project_energy
│  └─ step_trace
└─ 可选 run_l4_replay → 有 step_feedback 时 aggregate_binding → 重跑目标 run_case
write_fidelity_report → CSV、JSON、Markdown、HTML、SVG 和时间线
```

`run_training_fidelity` 返回内存中的结果，CLI 再调用 `write_fidelity_report`。同一次研究按模型和卡数缓存全局图结构，每级重新绑定时间。`--levels` 省略时依次运行 L0–L4，显式指定时按给定顺序执行，重复或未知级别会被拒绝。

| 输入 | 校验和后续用途 |
|---|---|
| `models`、`cards`、`su_size`、`fsdp`、`ep`、`mapping` | 卡数候选互异，分别能被 SU 大小、FSDP 大小和 CP 整除。EP 整除 FSDP 和各模型专家数。SU 大小须命中 `hardware.su_rtt_us` |
| `sequence_length`、`local_sequence_length` | 前者是后者的正整数倍。模型隐藏维度能被头维度整除，查询头数能被 KV 头数整除，top-k 不超过专家数 |
| `hardware`、`assumptions`、`source` | 标称速率乘效率得有效速率。`calibrated_efficiencies` 覆盖同名效率，要求提供校准来源。`hbm_limit` 取 0.85 至 0.90 |
| `schedule`、`compute`、`network` | 分块、预取与重叠策略，计算流水、缓存与采样预算，分包、多跳、缓存阈值与流控。后两项可用默认值 |
| `ascend`、`operator_model`、`mgraph` | 分别也可经 `--ascend-profile`、`--operator-profile`、`--mgraph [PROFILE]` 传入。同一项内联和外部配置互斥 |
| `energy`、`--l4-replay` | 可行 L4 的能耗后处理，以及匹配一个 L4 场景的独立窗口。窗口配置决定是否回填 |

原始示例见[大规模清单](../../examples/training_fidelity.yaml)和[小型按形状清单](../../examples/training_fidelity_operators.yaml)。旧报告中若只列三个代表矩阵或只列 FP8，请先确认运行时有无 `operator_model`。

## 2. 共用工作量和 L0 下界

### 2.1 参数、负载与容量

[Model.inventory 和 Bucket.workload](../../supernode_sim/case_studies/weak_scaling/inputs.py) 复用[张量清单](../../supernode_sim/components.py)和[因果对计数](../../supernode_sim/training_attention.py)。下列符号中 `C` 为卡数，`S` 为完整序长，`s` 为每卡 token 数，`L` 为层数，`H` 为隐藏维度，`F` 为 FSDP 域大小，`E` 为 EP 大小。`P`、`A`、`R` 依次为总参数、活跃参数和全部路由专家参数。

```text
CP = S / s                         全局序列数 = C / CP
全局有效 token = C × s              每卡因果对 q = S × (S + 1) / (2 × CP)
稠密与共享参数 D = P − R             活跃路由参数 Ar = R × top_k / experts
每卡持有参数 U = P / F              每卡有效计算量 = 6 A s + 12 H L q
```

完整等长序列包含注意力对角线。默认 FP8 工作权重和 BF16 梯度下，常驻模型状态每参数为 `1 + 1/32 + 2 + 4 + 8` B，对应权重、缩放、梯度、主权重和 Adam 双矩。还要加入工作区、聚合与预取、未分片梯度、各层输入、注意力和 MoE 缓冲。[healthy()](../../supernode_sim/case_studies/weak_scaling/performance.py) 把它们加总后与 `hardware.hbm_bytes × assumptions.hbm_limit` 比较。超限时返回 `infeasible`，没有步时，不能按零秒纳入排名。

### 2.2 四类计算

令 `w` 和 `g` 分别表示工作权重和梯度的字节宽度，默认取 1 和 2。`V = 4 × kv_width × S` 是一份完整 KV 面板集合的字节数，`I` 是专家中间维度。下表为细化之前每卡每步的基础账目，表达式中的空格或相邻符号表示乘法。

| `operator_work_per_rank` | 执行 FLOPs | 基础 HBM 读写字节 |
|---|---:|---:|
| `dense_and_shared` | `8(A−Ar)s` | `(2w+g)D + 8LsH` |
| `causal_attention` | `16HLq` | `4L(V + 4sH)` |
| `routed_experts` | `8Ar s` | `(2w+g)R/E + 16Ls top_k (H+I)` |
| `adam` | `15U` | `28U` |

前向、重算、输入梯度和权重梯度近似四次前向等价工作。有效工作只计正常前向与反向，因此公式系数是 6 和 12，执行工作用 8 和 16。Adam 单列。`executed_model_flops_per_step` 是上述模型级执行口径，分块补齐还要查局部 `executed_flops`，不要把二者继续相加。

### 2.3 七类通信与域内比例

令 `t = min(attention_tiles, s)`，`c = min(moe_chunks, s)`，`a = w + 1/32`（FP8）或 `a = w`（BF16）。[通信生成逻辑](../../supernode_sim/case_studies/weak_scaling/performance.py)先算每次完整载荷，再扣除本地份额。表中使用默认连续 EP 放置。

| 通信族 | 组大小 G | rank 步长 | 每次完整载荷 B | 调用次数 n | 阶段 p |
|---|---:|---:|---:|---:|---:|
| CP KV/dKV | CP | 1 | `V/t` | `4Lt` | 1 |
| EP Dispatch/Combine | E | 1 | `2s top_k H/c` | `6Lc` | 1 |
| 稠密 AG | F | 1 | `aD/L` | `2L` | 1 |
| 专家 AG | F/E | E | `aR/(EL)` | `2L` | 1 |
| 稠密 RS | F | 1 | `gD/L` | `L` | 1 |
| 专家 RS | F/E | E | `gR/(EL)` | `L` | 1 |
| 外层 DP AR | C/F | F | `gU` | 1 | 2 |

`striped_ep` 把 EP 步长改为 `F/E`，专家分片组步长改为 1。`local_peer_fraction` 计算规则组内有序对端中落在同一 SU 的比例 `f`，借助周期性和整数计数避免枚举全体卡对。

```text
每卡整步发送净荷 Bsend = n × p × B × (G−1) / G
Bsu = f × Bsend                     Bso = (1−f) × Bsend
每阶段轮数 r = ceil(log₂ G)          整步逻辑轮次 N = n × p × r
```

组大小为 1 时净荷和轮次都为零。这是均匀对端交换和对数启动的近似。若关注实际环序、通道或不等长消息，应另给通信结构。

### 2.4 从下界到基线

对计算族 `i`，记执行量为 `Fi`、基础字节为 `Bi`、有效算力为 `Pi`。默认计算速率为 FP8 标称峰值乘计算效率，Adam 再乘 `fp32_to_fp8_peak`。`Bh`、`Bu`、`Bo` 是 HBM、SU、SO 有效带宽。

```text
L0 步时下界 = max(Σ Fi/Pi, Σ Bi/Bh, Σ Bsu/Bu, Σ Bso/Bo)

L1 计算服务 Ti = max(Fi/Pi, Bi/Bh)
L1 集合通信服务 Tj = N × τ + Bsu/Bu + Bso/Bo
τ = 0.5 × 10⁻⁶ × 适用 RTT（微秒）
```

完全同域时用 SU RTT，涉及跨域时取 SU、SO RTT 较大值。L0 在资源内求和后跨资源取最大值，L1 按计算族分别取最大值，通信在同一次集合预算中串计两域传输并引入启动，再交给调度器。共享函数里还有 DDR 项，当前 `training-fidelity` 调用未启用 DDR 卸载，该项为零。

默认 `MFU = training_flops_per_step / (C × 单卡装机峰值 × step_time_s)`，效率只作用于服务时间。`tokens_per_s = effective_tokens / step_time_s`。若存在 `mfu_basis=useful_time_at_dtype_peaks`，则按非辅助算子的不同精度装机峰值折算有效理想时间再除以步时，具体速率见 `mfu_peaks`。

## 3. L2–L4 如何计算局部服务

### 3.1 默认代表矩阵

[_Probes.operators()](../../supernode_sim/training_fidelity.py) 从 [representative_shapes()](../../supernode_sim/fidelity_ascend.py) 取三种代表 GEMM。以下三元组统一写成 `(M,N,K)`，矩阵乘法为 `[M,K] × [K,N] → [M,N]`。

| 计算族 | 代表形状 | 近似范围 |
|---|---|---|
| 稠密与共享 | `(s, H, H)` | 以方阵投影代表多个角色 |
| 因果注意力 | `(ceil(s/t), S, head_dim)` | 用一个 QK 面板的速率投影注意力工作 |
| 路由专家 | `(ceil(s × top_k / ((experts/E) × c)), I, H)` | 以均匀分配后的单专家单块投影代表专家族 |

Adam 沿用基础计时。对其余各族，等价次数 `a_eq = 族 FLOPs / (2MNK)` 可为小数，只用来换算速率。更新 `HBM = max(基础流量, a_eq × 探针流量)`，再取 `服务 = max(a_eq × 探针时长, HBM/Bh)`。这保留了原有流式访存下界，同时避免把同一段 GEMM 重算两次。该路径将多种矩阵方向合并，不能据此给某次权重梯度计算定时。

[compute_probe()](../../supernode_sim/fidelity_compute.py) 负责通用路径。令 tile 为 `(tm,tn,tk)`。

1. **L2 先求分块与流水。** `rows=ceil(M/tm)`，`cols=ceil(N/tn)`，`slices=ceil(K/tk)`，`waves=ceil(rows×cols/active_cores)`。补齐后执行量为 `2 × rows × cols × slices × tm × tn × tk`。通用路径对最忙核显式回放至多两个 K 切片并包含尾块。双缓冲稳态间隔取装载、搬运、矩阵计算三者最大值，单缓冲取搬运加上装载和矩阵计算中的较大值。整次服务取流水、补齐计算、输入传输加输出排空三项的最大值。
2. **L3 再算读量与尾处理。** `_memory` 取相邻输出块并沿 K 分层抽样，用组相联 LRU 缓存分别统计 A/B 面板缺失。投影读量不低于必读数据。若指定协作复用组，组内面板覆盖决定读量，LRU 样本用于诊断。`_epilogue` 模拟向量读、转换、写回，按步长与端口数计算 UB Bank 冲突。
3. **L4 细化瓶颈。** 向量尾处理在写后读依赖的基础上，进一步约束可用寄存器、发射间隔、指令延迟和在途上限。读缺失映射到通道、Bank 和开行，按最忙 Bank、通道总线与跨 Die 桥的最慢服务限制读带宽，L2 缓存路径还受片上网络限速。行调度只覆盖读缺失。通用路径的微操作计数主要来自向量尾处理，Ascend 路径另有[矩阵流水模板](../../supernode_sim/fidelity_pipeline.py)和[向量模型](../../supernode_sim/fidelity_vector.py)。

### 3.2 按正反向形状分别计时

**需要判定前向和反向的性能差异时，启用 `operator_model`。** 要复现[第 04 篇](04-design-rationale.md)的数字，直接使用[原始 8 卡清单](../../examples/training_fidelity_operators.yaml)，保留其分块、效率和路由行数。若想单独试验无拟合规则的方案，在清单副本中用以下最小配置替换整个同名项。该方案会改变模型假设和结果。

```yaml
operator_model:
  source:
    status: assumed
    description: 按形状和资源约束推算，未使用实测核时长。
  gemm_policy: dataflow
  fused_policy: staged
```

在这份 8 卡清单副本上，L1 和 L4 均能输出四种 K 投影阶段。若改用 `--operator-profile`，外部文件只放 `operator_model` 下的内容，主清单中移除该项。需要追踪各阶段对通信重叠的影响时再加 `--mgraph`。

[training_services()](../../supernode_sim/fidelity_kernels.py) 按角色和阶段展开注意力投影、路由、共享专家和输出层。以 `Y=XW` 为例，令 `X` 为 `M×K`，`W` 为 `K×N`。反向假定需要同时计算输入梯度与权重梯度。

| 阶段 | 算术表达式 | 传给 GEMM 的 `(M,N,K)` | 常规输出 |
|---|---|---|---|
| `forward` 前向 | `XW` | `(M,N,K)` | BF16 |
| `recompute` 重算 | 重新计算 `XW` | `(M,N,K)` | BF16 |
| `dgrad` 输入梯度 | `dY × Wᵀ` | `(M,K,N)` | BF16 |
| `wgrad` 权重梯度 | `Xᵀ × dY` | `(K,N,M)` | FP32 |

每一行的逻辑 FLOPs 都是 `2MNK`。输出平面决定可并发的 tile 数，归约维决定每块串行累加长度，数据宽度决定流量。相同 FLOPs 可以有不同的耗时。重算与前向形状相同，若配置的阶段规则不同，二者的服务也能不同。这里的 `wgrad` 输出精度与梯度分片通信使用的 `gradient_dtype` 分开配置和解释。

- [KernelEstimator.gemm()](../../supernode_sim/fidelity_kernels.py) 的实现匹配键包括 `implementation`、`phase`、`dtype`、`output`、`m`、`n`、`k`。默认 `fixed` 可按键覆盖效率、tile、复用与时长下限。启用 [dataflow](../../supernode_sim/fidelity_gemm.py) 后按资源约束估算利用率和分块，不能同时提供拟合规则或 `calibration_scope`。此时 `gemm_schedule` 可从默认的 `estimate` 切到 `replay` 或 `search`，比较候选分块的波次调度。
- L1 已按形状计算基础读写量 `(M+N)K × 输入宽度 + MN × 输出宽度`。L2 起探针给出补齐执行量、访存和流水约束。单次服务等于 `max(arithmetic_s, memory_s, floor_s) + launch_s`，其中 `floor_s` 可包含流水和规则给出的下限。
- FlashAttention 和分组专家按 `forward / recompute / backward` 区分，`fused_policy: staged` 可进一步拆出[融合阶段](../../supernode_sim/fidelity_fused.py)。Flash 反向包括 dV、dP、dS、dQ、dK 等阶段，归约部分和可能引入额外读写。专家反向分别考虑 down 与 gate/up 的输入梯度和权重梯度。专家权重梯度沿路由行归约，可配置分段归约及梯度累加。本地 `moe.rows` 长度须等于本地专家数，各项之和为 `s × top_k`。归一化、转置、量化等按对应模型或显式辅助工作计费。
- 主算子 FLOPs 乘调用次数后应还原对应族的逻辑工作量。族服务取主算子时间合计与原有流式访存下界的较大值，再加额外工作。全局调度按主算子阶段服务占比拆分族预算，`dgrad` 与 `wgrad` 归入反向。默认逐层事件仍以族为单位，若需要两种梯度分别触发通信桶，应把它们写成独立 DAG 节点。

详见[设计原理中的同 FLOPs 对照](04-design-rationale.md)。矩阵方向已影响预测，但框架真实转置、布局转换、中间量落地、内核融合、分片和启动开销还需实现或轨迹证据。

### 3.3 分包和拥塞如何换算成集合通信时间

[_Probes.transfers()](../../supernode_sim/training_fidelity.py) 在 SU 和 SO 分别对有载荷的域调用 [network_probe()](../../supernode_sim/fidelity_network.py)。

```text
每域代表消息 = 该域每步净荷 / N
该族服务 = 公共启动 N × τ + Σ域 N × (探针服务 − 该域单向传播)
```

公共启动已包含一次适用传播，扣除探针内该项可避免重复。`N` 是整步逻辑轮次，零载荷的域直接跳过。网络探针中的 `rounds` 保存这个乘积，`comm_by_collective` 内的 `rounds` 只表示每阶段轮数。

| 级别 | 局部窗口的实现 | 投影规则 |
|---|---|---|
| L2 | `_pipeline` 逐包逐跳存储转发，保留头部和短尾包 | 一次传播与填管，加该消息单路径线上字节除以带宽。逐跳流量另乘跳数 |
| L3 | `_finite_switch` 把相同总流量分到有限入口，在一个汇聚点模拟 FIFO、上游滞留、PFC 暂停和 ECN 调速 | 将样本中超过理想填管和串行化的额外时间按线上字节比例放大。暂停和标记计数仅限样本 |
| L4 | `_credit_switch` 只处理 `l4_credit_domains` 选中的多跳域。逐包向上对齐 Flit，槽数为 `min(credit_flits, floor(buffer_bytes/flit_bytes))` | 发送时占槽，返回后复用。另加窗口吞吐下界，防止短样本尚未用完信用即结束。未选多跳域沿用 L3 |

单跳没有交换机反馈。`NetworkSpec` 默认两个域采用信用机制，[大规模示例](../../examples/training_fidelity.yaml)显式只选 SU。`max_sample_events` 限制样本规模，超限应调整预算或缩小采样并重查收敛性。

## 4. 服务如何转为步时

### 4.1 压缩阶段图

设 `η = overlap_efficiency`，`Acp`、`Aep` 为注意力与路由专家计算时长，`Tcp`、`Tep` 对应 CP 和 EP 通信时长，`Tag` 为两类 AG 总时长。由 [overlap_budget()](../../supernode_sim/case_studies/weak_scaling/performance.py) 求得隐藏服务预算。

```text
Ocp   = η × (1−1/t) × min(Tcp, Acp)
Oep   = η × (1−1/c) × min(Tep, Aep)
可预取窗口 = max(0, 总计算 − Adam − Ocp − Oep)
Ofsdp = η × (1−1/L) × min(Tag, 可预取窗口)    启用预取时，否则为 0
```

[bounded_timing()](../../supernode_sim/fidelity_mgraph.py) 先发暴露 AG，再把 CP/EP 通信和预取拆成可并行区间，逐族汇合，最后执行 RS、外层 AR 和 Adam。结果可复核为 `总计算 + 总通信 − Ocp − Oep − Ofsdp`。当分块数为 1 时，对应的块间重叠预算为零。

### 4.2 逐层跨卡图

[TrainingPlan](../../supernode_sim/fidelity_mgraph.py) 构造单卡程序，检查每个非平凡通信组的调用次数，与通信载荷表对齐。`_partition` 按各卡扰动和每种通信组可见的对端状态集合迭代分组。相同状态共享时间表，统计时保留 `multiplicity`。默认 `max_events=250000` 约束实际展开和跟踪规模，非均匀分组另有 `max_partition_ranks=1000000` 预算。

[mgraph.schedule()](../../supernode_sim/mgraph.py) 将显式依赖和同流顺序合并。某一同步操作在 rank `i` 的时钟满足以下关系。

```text
ready_i         = max(各前驱 end)
start_i         = max(ready_i + gap_i, release_i)
service_start   = max(同一组各 rank 的 start_i)
wait_i          = service_start − start_i
end_i           = service_start + 本 rank 的服务时间
step_time       = max(各 rank 的结束时刻)
```

本地计算从自己的 `start_i` 开始，不需等对端。`gap_us` 是相对间隙，`release_us` 是相对步起点的绝对释放下界，`service_scale` 只缩放服务。组内汇合不会把早到等待写入通信主体。沿 `arrival_id` 找到最后到达者，再沿 `blocker_id` 回溯其前驱，并列时保留一条关键路径。

### 4.3 局部证据如何反馈

**芯片与算子。** [resolve_rates()](../../supernode_sim/fidelity_ascend.py) 按芯片额定峰值、可用 AIC、频率及出口带宽限制有效速率。仅指定 `ascend.profile` 可以与 `operator_model` 同用。另给 `ascend.kernels` 的 NPUSim CA 捕获针对默认代表矩阵，与 `operator_model` 互斥。核验形状、精度、阶段、实现、频率和物理下界后，`validate` 仅对照，`calibrate` 才按调用覆盖替换 L1–L4 的部分服务，保留计算和 HBM 下界。

**多卡通信。** [run_l4_replay()](../../supernode_sim/fidelity_replay.py) 匹配一个可行 L4 场景，在显式窗口里模拟操作依赖、分块消息和逐跳端口。未配置反馈时单独导出。开启反馈后，[aggregate_binding()](../../supernode_sim/fidelity_feedback.py) 校验类型、组成员和覆盖量，默认 `collective_body` 用同组平均发送净荷计算覆盖率，并按最后活跃成员到达至结束的通信主体计时。`rank_window` 使用选定 rank 的窗口，可能带入早到等待。

```text
覆盖比例 f = 窗口每卡覆盖净荷（含 repeats） / 整步该族每卡净荷
新族服务 = (1−f) × 原族服务 + 覆盖部分的替换时长
```

替换后重跑同级调度并核对分域字节、包数与逐跳流量。原场景在顶层 `l4_reference`，新场景在 `cases[]`，`network_probes` 保留替换前的样本。全局模式下先调整族预算，再拆分调用并施加各卡扰动。局部窗口中的具体偏差需单独声明。

**功耗。** [project_energy()](../../supernode_sim/fidelity_energy.py) 依据执行工作、Adam、HBM、静态板功耗和逐跳字节估能。板功耗与集群功耗的边界不同，外部互联只进入集群项。混合精度要提供匹配的能耗系数，缺少向量能耗参数时检查 `energy.scope`。

## 5. 复跑与验收

以下命令从仓库根目录运行。使用 Python 3.11+ 和[项目依赖](../../pyproject.toml)。每组对照独立输出，便于逐项比较。

```powershell
$py = '.\.venv\Scripts\python.exe'
$out = 'outputs/architecture-check'
$small = 'examples/training_fidelity_operators.yaml'

# 规则 MoE，大规模压缩筛选。两个模型 × 两个卡数 × 五级
& $py -m supernode_sim training-fidelity examples/training_fidelity.yaml -o "$out/large"

# 同一 8 卡两层模型，全局无扰动与单次间隙
& $py -m supernode_sim training-fidelity $small --mgraph --levels L1 L2 L3 L4 -o "$out/base"
& $py -m supernode_sim training-fidelity $small --mgraph examples/mgraph_training.yaml --levels L1 L2 L3 L4 -o "$out/slow"

# 压缩 L4，窗口清单内启用了 step_feedback
& $py -m supernode_sim training-fidelity $small --levels L4 --l4-replay examples/l4_replay_operators.yaml -o "$out/window"

# 只取 K 投影，service_s 为单次服务，calls 是每卡整步调用数
Import-Csv "$out/base/kernel_breakdown.csv" |
  Where-Object { $_.role -eq 'attention.k' -and $_.level -eq 'L4' } |
  Select-Object phase,m,n,k,dtype,output,flops,executed_flops,hbm_bytes,pipeline_cycles,service_s,calls
```

若只有无时长算子结构或已经对齐的事件，选择下面的补充路径。它们没有自动串入上述分级预测。

```powershell
$tools = 'skills/supernode-modeling/scripts'
& $py "$tools/run_training_dag.py" examples/training_dag_study.yaml --graph examples/training_dag_synthetic.yaml --ports examples/training_dag_ports.yaml --levels L4 -o "$out/dag"
& $py "$tools/run_mgraph.py" --trace examples/mgraph_window.yaml --edits examples/mgraph_edits.yaml -o "$out/trace"
```

- [无时长图编译器](../../supernode_sim/fidelity_dag.py) 读取形状、工作量、通信组、流序与桶，交给[共享资源调度](../../supernode_sim/fidelity_contention.py)。该路径拒绝实测时长注入、拟合规则、CA 捕获和已校准效率。`--ports` 要求协议和分桶机制。`--schedule` 可引入[依赖与信号](../../supernode_sim/fidelity_dag_schedule.py)、[FSDP 预取及梯度队列](../../supernode_sim/fidelity_fsdp.py)和[集合通信命令处理](../../supernode_sim/fidelity_control.py)。命令处理占用发起流和控制引擎，不占用数据端口或 HBM。示例只含一段前反向，省略损失与优化器，不能直接作为完整步时。
- [带时长回放](../../skills/supernode-modeling/scripts/run_mgraph.py) 用同步事件恢复服务与间隙，先检查基线，再修改候选。若只有单卡事件，未观测的对端等待无法可靠拆分。示例基线和两个候选分别为 30、30、22 µs。

| 验收步骤 | 检查对象和判据 |
|---|---|
| 1. 检查状态 | `complete` 全部可行，`partial` 部分可行，两者 CLI 返回码均为 0。全部不可行返回 3，输入错误通常返回 2。逐项检查 `status` 和 `reason` |
| 2. 对齐工作量 | 固定清单和映射、无局部反馈时，五级的 `training_flops_per_step`、`hbm_peak_bytes`、`su_sent_bytes`、`so_sent_bytes` 应一致。`hbm_access_bytes` 和线上字节允许变化 |
| 3. 对齐归因 | `operator_trace.activity.totals_s` 中仅计算、仅通信、重叠与可选空闲之和等于步时。CSV 的 `overlap_s` 为标量，L1–L4 场景 JSON 的同名字段是分轴字典 |
| 4. 验证全局图 | `mgraph_rank_states.csv` 中状态重数之和等于卡数。按场景核对关键计算、关键通信和关键延迟之和。用 `mgraph_events.csv` 查先后与汇合，不累加各卡等待 |
| 5. 检查覆盖 | `expansion` 记录实际展开规模。默认矩阵查 `compute_probes`，按形状查 `kernel_details` 与 `kernel_breakdown.csv`。融合阶段可在 `kernel_stages.csv` 用 `kernel_id` 关联，不把可重叠子阶段再次叠加 |
| 6. 区分两条对照 | `mgraph.comparison` 比较同级无扰动基线，`l4_reference` 比较回填前的同级结果。避免同时换调度范围和协议再做单因素归因 |

### 维护与扩展时的测试位置

新增计算机制可先在 [test_fidelity_compute.py](../../tests/test_fidelity_compute.py)、[test_fidelity_kernels.py](../../tests/test_fidelity_kernels.py) 和 [test_fidelity_gemm.py](../../tests/test_fidelity_gemm.py) 核对形状、补齐、速率与流量。新增通信机制可先核对 [test_fidelity_network.py](../../tests/test_fidelity_network.py) 和 [test_fidelity_feedback.py](../../tests/test_fidelity_feedback.py) 的覆盖与替换条件。改变调度依赖要再查 [test_fidelity_mgraph.py](../../tests/test_fidelity_mgraph.py)、[test_fidelity_dag_schedule.py](../../tests/test_fidelity_dag_schedule.py) 与[整步测试](../../tests/test_training_fidelity.py)。

```powershell
$checks = (Get-ChildItem tests -File |
  Where-Object { $_.Name -match '^test_(fidelity.*|mgraph.*|training_fidelity|training_dag_cli|scale_algebra)\.py$' }).FullName
$tempForChecks = 'outputs/architecture-check/pytest-' + [guid]::NewGuid().ToString('N')
& $py -X utf8 -m pytest -q $checks --basetemp $tempForChecks
```

测试验证实现的一致性。要评价绝对预测误差，还需要同硬件、同框架、同计时边界的独立观测，详见[第 04 篇](04-design-rationale.md)。
