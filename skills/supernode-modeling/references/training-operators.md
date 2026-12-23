# 分级训练的形状、融合算子与整步反馈

适用于 `training-fidelity` 的均衡整步估算、单个真实形状的服务诊断，以及 L4 多卡窗口与整步的联合分析。以下配置和时长均为合成示例。已有清单省略 `operator_model` 就沿用原有同构探针，窗口不声明 `step_feedback` 就只生成独立回放。

## 快速复跑

在仓库根目录，用项目的 Python 3.11+ 解释器运行。

```powershell
python -m supernode_sim training-fidelity examples/training_fidelity_operators.yaml --l4-replay examples/l4_replay_operators.yaml -o outputs/typed-training
```

[训练清单](../../../examples/training_fidelity_operators.yaml) 演示 FP8 权重、分形状效率、GQA、非均匀专家行数与额外小算子。[多卡清单](../../../examples/l4_replay_operators.yaml) 演示 BF16 投影、打包滑窗注意力、双环预取、晚到卡和组屏障。用 `cases.csv` 和 `operator_trace.html` 看 L0–L4；`kernel_breakdown.csv` 给出本地算子的单次量与每卡调用数。窗口的 `l4_replay/kernels.csv` 是声明的本地形状，`operations.csv` 是加入争用、到达差与同步后的结果。

## 算力与数据流

- 在训练清单内写 `operator_model`，也可用 `--operator-profile 文件` 传入其内部映射。需要 `source`。同一份清单中不能再引用旧三族形状的 `ascend.kernels` 捕获。可同时使用不含捕获的 Ascend 微架构参数。
- `rules` 的匹配键为实现名 `implementation`、阶段 `phase`、输入 `dtype`、输出 `output` 和实际 `m,n,k`。阶段为 forward、recompute、dgrad、wgrad。输入可用 fp8、bf16，输出另支持 fp32。未命中回退到当前硬件有效效率。命中后替换效率，保留物理峰值与核数上限。可单独给出 `floor_us`，作为设备服务下界。不要把含主机、其他流等待或跨卡同步的总时长写入这个下界。
- 原生整步使用 `attention.q/k/v/output`（例如 `attention.q`）、`moe.router`、`moe.shared.gate_up`、`moe.shared.down`、`output` 作为投影实现名。按前向、完整重算、输入梯度、权重梯度分别计费。默认工作权重 `weight_dtype: fp8` 含 1/32 比例尺，改为 bf16 会同步调整权重驻留、预取与 AG。梯度 `gradient_dtype: bf16` 可选 fp32，影响驻留、归约与外层同步。工作权重默认决定计算精度，`role_dtype` 可对投影、flash 和 megamoe 单独覆盖本地计算，通信精度不随之变化。梯度矩阵输出按 FP32 累加。混合计算下报告相应类型峰值的理想用时占比。需要能耗时 BF16 须提供 `energy.bf16_pj_per_flop`，向量运算另给 `vector_pj_per_op`。
- `tile: [M,N,K]` 选分块，`reuse: [行块数,列块数]` 描述 K 维同步推进、同组跨核共享 L2 输入面板的假设。两项均可按匹配规则覆盖。L2 按每个 tile 的读取量计费，L3/L4 指定 reuse 后按每组每面板一次填充计 HBM，仍按每核读取计 L2。检查组大小、L2 容量、L1、L0 与 AIV UB。该假设不保证真实替换策略，缺少复用依据时省略，保留冷缓存抽样。L2 样本命中率仅用于诊断。不能用 `min(原始字节, 实测时间 × 峰值带宽)` 消去不一致。
- 保留计算、访存、流水与实测时长四个约束，取同时满足它们的服务下界。L0 不使用经验时延或启动成本。L1–L4 调度前才应用服务变化。分组计算的额外访存可改变 HBM 流量估计，不能改变有效训练 FLOPs。计算阶段的分项占比按服务需求分摊，分项不是板上逐指令顺序。

## 按运行拟合

```powershell
python skills/supernode-modeling/scripts/fit_training_kernels.py examples/training_fidelity_multirank.yaml examples/training_kernel_samples.yaml -o outputs/shape-fit
python -m supernode_sim training-fidelity examples/training_fidelity_multirank.yaml --operator-profile outputs/shape-fit/operators.json --levels L4 -o outputs/shape-check
```

[测量清单](../../../examples/training_kernel_samples.yaml) 分开指定 fit_run、check_run 与候选 tile。每个形状用拟合组的单次设备调用时长中位数，先核对补齐计算的峰值下界，再在候选分块和物理效率范围内比较完整流水服务。只在冻结规则后读取对照时间。检查 `scores.json` 的匹配范围、下界冲突、候选失败原因、逐形状误差与未匹配形状。MAE 按不同形状等权。导入时核对算力、时钟和存储参数，模型或实现变化后重新验证。若真实算子实现名与原生清单角色不同，在窗口内指定实际实现，或在有实现身份依据时建立明确映射。

## 融合算子和小算子

在显式窗口的 `kind: compute` 操作里指定 `kernel`。与 `duration_us` 或 `family + fraction` 三选一。同一操作在多个 rank 上引用相同工作量。各卡有不同行数时可拆成各自的本地操作并用同流顺序衔接。

| kernel.kind | 关键字段和计算口径 |
|---|---|
| gemm | 签名与规则一致。输入和输出按各自字节计费，FP32 累加不随精度缩减 |
| flash | `lengths` 给出按文档切分的长度，`window` 含自身，缺省为全局因果。另给 heads、kv_heads、qk_dim、v_dim、partitions。按实际因果位置对和分块访问计算 QK、PV、softmax 与 KV 复用，不写回整张分数矩阵。反向考虑 dQ、dK、dV。partitions 是工作量均分数；输入已是单卡维度时不再除 CP |
| megamoe | 本地专家的 `rows` 列表、hidden、intermediate、dtype、phase。将门控、上投影与下投影联合计费。每专家分别补齐，零行不触发权重访问。整步可给 `moe.rows`，必须匹配本地专家数与总路由行数，否则使用均衡整数分配。`rows_per_tile`、`weight_reuse`、`spill_bytes_per_element` 控制组装和中间落盘。网络 dispatch/combine 仍在通信图中，只计一次 |
| router、quantize、transpose、scatter、norm、activation | `elements`、dtype、可选 top_k、launch_us。路由打分 GEMM 独立。可用 `bytes_moved` 与 `operations` 替换分析量，适配真实索引、转换和搬运实现 |
| barrier | kernel 内用正的 `launch_us` 表示本地固定开销，零网络需求。需要等所有参与卡时用顶层 `kind: barrier`，等待各卡本地前驱和 ready_us，避免再加同一段等待 |

清单的 `flash` 可选 query_tile、key_tile、kv_reuse、efficiency 和 softmax_ops_per_pair。`moe` 可另给 efficiency 和 launch_us。不同于按通信块拆 GEMM，改变 `moe_chunks` 不改变每个专家的数学工作量和本地权重读取模板。仅将未覆盖的小算子填入 `auxiliary_per_layer`，这里每项每层每步一次。已知本地 Adam 有效速率可设置 `adam_effective_Bps`，不会调整全局 HBM。分组和融合函数是有容量约束的分析模型，需要实际行数、分块和独立实测确认。

## 将局部结果传回整步

显式窗口可选 `step_feedback: {target: fsdp_ag_expert, rank: 0, operations: [expert_ag], repeats: 1}`。目标可用 fsdp_ag_dense、fsdp_ag_expert、fsdp_rs_dense、fsdp_rs_expert、dp_gradient_ar、cp_kv_and_dkv、ep_dispatch_combine。后两种在窗口中用 AllToAllV。要求实际集合通信类型、组大小、组成员和布局相符，同一目标的窗口不能交叠。选择有代表性的 rank 和次数。覆盖率为选定 rank 的有效发送量乘次数除以原目标总量，超过总量会拒绝。

只替换该比例的旧服务，保留未覆盖部分。重新计算预取和暴露、阶段图、吞吐、MFU、分域流量、投影包数、能耗和 Trace。不会把背景流、整个窗口或消费者等待再次追加到步时。原始候选在 `l4_reference`，调整后的结果在对应 `cases[]`，`replay_feedback` 给出覆盖率和净变化。对同一目标内部启动占比很不同的样本，应改用下述逐事件绑定。多卡局部样本不等价于全网同时回放。

已有逐层依赖图时，用 [bind_dag](../../../supernode_sim/fidelity_feedback.py) 绑定 [多流调度](training-fidelity.md#多流通信与带宽竞争)。调用 `bind_dag(events, window, rank, {event_id: [op_name]})`，返回新图。每个目标须提供 collective、ranks 及各 leg 的实际 `size` 字节，精确匹配操作与发送量。窗口时长作为并行的无带宽时间下界，原资源需求和依赖保留，超过已有服务才会推迟完成。不能把整个多卡窗口的等待软加到每个消费者。运行 `replay` 后对照关键消费者、字节守恒及整步变化。
