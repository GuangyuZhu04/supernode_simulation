# DeepSeek-V4.1-Flash 减层训练中，TorchTitan 对步时的影响

[Issue #5](https://github.com/GuangyuZhu04/supernode_simulation/issues/5) · [v2 对照](issue5-v2.md) · [补采清单](https://github.com/GuangyuZhu04/supernode_simulation/issues/5#issuecomment-7939739857) · [单卡验证脚本](../../ascend950_titan/tools/probe_expert_step.py)

**框架会改变设备上实际执行的工作。最值得查的是专家分片上的本地转换、梯度打包和裁剪，其次是标准 EP 的同步等待。** AdamW 的误差还涉及 PyTorch、torch-npu 和 CANN 的设备实现。现有四组数据可以量化需要解释的差额，无法将差额直接归为 TorchTitan 自身的耗时或换框架后的收益。

本次按用户确认的同一套环境，核查[减层配方](../../ascend950_titan/titan_recipe.py)、[启动覆盖项](../../ascend950_titan/run.py#L19-L29)、[固定的 TorchTitan-NPU c787b59e 源码包](../../ascend950_titan/env/README.md)、TorchTitan v0.3.0 和 PyTorch v2.14.0。本文按服务器实测的 CP=2、原层号选层分析。仓内基础入口仅有 CP=1 和前缀裁层，服务器最终配置、容器内补丁、逐算子 trace 尚未取得。以下区分源码路径、估算与实测。

## 一、先比较只增加一个 Reuse 层的两次实验

取 [2] → [2,3]，同样保留 Full 源层、词表和输出头。各列是两次运行中位数之差，单位 ms。两次运行仍可能有不同的路由和时序。

| 量 | 训练增量 | v2 L1 增量 | 训练多出的增量 |
|---|---:|---:|---:|
| 慢卡 wall | 281.99 | 82.30 | **199.69** |
| rank0 Computing | 268.87 | 82.33 | 186.54 |
| 其中 AdamW | 152.05 | 36.54 | **115.51** |
| 其余计算 | 116.82 | 45.79 | **71.03** |
| rank0 暴露通信 | 9.74 | −0.03 | 9.77 |

后两项计算按优化器串行收尾近似，AdamW 使用 kernel 累计时间。wall 和设备时间的边界不同，不能强行将分项相加。实测向量族同期增加 60.44 ms，属于其余计算的诊断线索，不能再加到 71.03 ms 上。

仅用 Python 空等无法解释这些结果。即便扣去全部 msprof Free，四组 rank0 Stage 仍比 v2 L2 步时多 135.70、172.14、334.44、345.49 ms。框架还会改变设备忙时、通信等待和重叠，所以 Free 也不能用作框架影响的上限。

## 二、专家组宽为 1，FSDP 仍可能搬运整层专家参数

[TorchTitan 的并行维度](https://github.com/pytorch/torchtitan/blob/v0.3.0/torchtitan/distributed/parallel_dims.py#L273-L280)给出专家分片组大小 `efsdp = dp_shard × cp × tp / ep = 4 × 2 × 1 / 8 = 1`。此时专家没有跨卡权重汇聚及梯度分片流量。随仓插件 `extensions/torchtitan/distributed/fsdp.py` 第 159–264 行仍将专家和稠密参数分别交给 FSDP2 管理。[PyTorch 按进程组拆分参数](https://github.com/pytorch/pytorch/blob/v2.14.0/torch/distributed/fsdp/_fully_shard/_fsdp_init.py#L488-L533)。

按[分组专家权重](https://github.com/pytorch/torchtitan/blob/v0.3.0/torchtitan/models/common/moe.py#L35-L53)，每层每卡持有 48 个专家，三个大张量合计 `N = 3 × 48 × 2304 × 5120 = 1,698,693,120` 个元素。假设全量微调、FP32 常驻、BF16 计算、FP32 归约、前向后重新分片，以下是单卡单层专家部分的**逻辑读写量**。

| 工序 | 字节/元素 | GB | 源码依据与条件 |
|---|---:|---:|---|
| 两次准备 BF16 权重 | 20 | 33.97 | [取参数输入](https://github.com/pytorch/pytorch/blob/v2.14.0/torch/distributed/fsdp/_fully_shard/_fsdp_param.py#L1113-L1118)每次 FP32→BF16 读写 6 B，随后[单卡路径 copy](https://github.com/pytorch/pytorch/blob/v2.14.0/torch/distributed/fsdp/_fully_shard/_fsdp_param_group.py#L447-L469)读写 4 B。按前向和反向各一次，重算不再另乘一次 |
| BF16 梯度打包成 FP32 | 6 | 10.19 | [foreach_reduce](https://github.com/pytorch/pytorch/blob/v2.14.0/torch/distributed/fsdp/_fully_shard/_fsdp_collectives.py#L592-L631) 的 [chunk_cat](https://github.com/pytorch/pytorch/blob/v2.14.0/torch/distributed/fsdp/_fully_shard/_fsdp_collectives.py#L778-L786) |
| 本地除以 1 和复制 | 16 | 27.18 | 默认分支若分别执行两次 FP32 读写。若只做复制，则为 8 B、13.59 GB |
| 梯度裁剪 | 12 | 20.38 | [EP 与非 EP 分开求范数和缩放](https://github.com/pytorch/torchtitan/blob/v0.3.0/torchtitan/distributed/utils.py#L680-L743)，梯度读一遍求范数、再读写一遍乘系数。[标准实现](https://github.com/pytorch/pytorch/blob/v2.14.0/torch/nn/utils/clip_grad.py#L164-L179)即使系数钳制为 1 也会执行乘法 |
| **合计，不含 AdamW** | **54** | **91.73** | 仅对应以上执行假设 |

把这些字节按 v2 的 1.31072 TB/s 串行折算为 69.98 ms。若没有除 1 临时量则为 59.62 ms，若还只做一次参数准备则为 46.66 ms。**量级足以值得检查，但数值接近 71.03 ms 并不能建立因果关系。** 同一对训练在 v2 L2/L3/L4 下的非 Adam 计算增量差仅为 37.23 / 45.35 / 44.51 ms。缓存、多流重叠、已有代理读写、临时量复用和算子性能都会改变净增量。不能把 69.98 ms 直接加到每一级。

### 一个可直接查证的临时张量

[TorchTitan](https://github.com/pytorch/torchtitan/blob/v0.3.0/torchtitan/distributed/fsdp.py#L27-L41)为了自己处理 token 归一化，将梯度除数设置为 1.0。[PyTorch 设置到各参数组](https://github.com/pytorch/pytorch/blob/v2.14.0/torch/distributed/fsdp/_fully_shard/_fully_shard.py#L646-L657)。组宽为 1 时，原生实现根据除数是否为空区分 `copy_(input / factor)` 与 `copy_(input)`。1.0 仍会走前一条路径。随仓插件 `patches/torch/distributed/fsdp/__init__.py` 第 73、172–202 行在特定开关和单卡无 AllReduce 条件下才把 1.0 改为空值。

若三张量拼成一组，一个 FP32 缓冲为 **6.328 GiB**。输入、输出和临时商可能在同一时刻存在。扣除梯度预算中的一份，另外两份约 12.66 GiB。原表峰值减训练状态约 14.3 GiB 且几乎不随层数变化，符合某个大缓冲按层复用的可能性。只有显存时间线显示峰值落在对应分配区间内，才能归因。

**优先验证**。定位 `FSDP::post_backward_reduce` 附近约 1,698,693,120 元素的 ChunkCat、Div、Copy 或等效设备任务及分配记录。核对实际分组、梯度类型和除数。确认环境支持后，用相同输入在两个新进程分别设 `TORCHTITAN_NPU_FSDP_RS_ALLOC_ON_COMPUTE_STREAM=0` 和 `=1`，在导入插件前生效。这个开关同时改变分配流，只有操作消失、显存区间、关键路径和数值一致性共同支持时才能解释差值。不要对稠密组取消归约。

## 三、AdamW 单独归因

[训练脚本](../../ascend950_titan/titan_recipe.py#L173-L177)新建了 AdamW 参数组并关闭 Engram。[TorchTitan 默认 fused](https://github.com/pytorch/torchtitan/blob/v0.3.0/torchtitan/components/optimizer/optimizer.py#L109-L164) 配合 [PyTorch AdamW](https://github.com/pytorch/pytorch/blob/v2.14.0/torch/optim/adam.py#L867-L897)。[公开的 Ascend op-plugin 26.3.0](https://github.com/Ascend/op-plugin/blob/26.3.0/op_plugin/ops/opapi/FusedAdamWKernelNpuOpApi.cpp#L53-L64)仍逐张量调用 `aclnnApplyAdamWV2`，与 issue 的核名吻合。公开 [CANN 9.3.0 beta 参考实现](https://github.com/hicann/ops-nn/blob/9.3.0-beta.1/optim/apply_adam_w_v2/op_kernel/arch35/apply_adam_w_v2_dag.h#L35-L87)含向量除法、开方等运算。需核对服务器实际 wheel 和内核版本，不能据公开实现断定实机瓶颈。

Top-6 限制每个 token 访问的专家数。有梯度的三个分组权重仍按整张量更新，不能只按 6/384 计费。三张量按 28 B/元素为 47.56 GB。按 issue 已观察到的约 317 GB/s 反算为约 150 ms，与新增 152.05 ms 同量级。这个速率来自同一批测量，不能独立证明是 HBM 慢、向量执行慢或参数分组慢。

### 单卡隔离实验

在原训练容器中选择空闲卡，进入 `ascend950_titan/` 运行以下命令。[脚本](../../ascend950_titan/tools/probe_expert_step.py)可单独复制，不读取模型或语料。默认只打印形状和逻辑字节。完整 48 专家测试的参数、梯度与两份矩状态约 25.31 GiB，另需临时空间和运行时内存。

```bash
python3 tools/probe_expert_step.py
python3 tools/probe_expert_step.py --npu 0 --experts 1
python3 tools/probe_expert_step.py --npu 0 --experts 48 --warmup 5 --repeats 10
```

它在单卡合成张量上分别测权重转换加复制、梯度打包、除 1 加复制、仅复制、局部裁剪和 fused AdamW。只比较同形状、同版本、同计时边界的结果。单卡值为带同步的 wall 时间，包含发起和等待。与原 profile 的设备核累计比较时，应另采这次回放的同类核时间。回放不含 DTensor、全局范数归约、TorchTitan 钩子或 HCCL。

- 若单卡三大权重的 AdamW 设备核已接近训练中的同形状核总耗时，优先校准下层算子。若单卡明显更快，再按同一张量拆分比较 DTensor、优化器钩子、并发和布局。
- 若 `divide_one_copy` 与 `copy_only` 相差很小，或原 trace 根本没有对应临时量，就降低对除 1 的归因。不能将所有独立计时相加当作整步收益。

## 四、哪些小工作在等待大工作

| 路径 | 可验证的机制 | 判别实验 |
|---|---|---|
| EP 路由与 CP | 随仓 `override/common/token_dispatcher.py` 第 266–297 行先交换计数，再进入 `patches/torchtitan/models/common/token_dispatcher.py` 第 124–156 行的 wait 和两次阻塞取回 split，之后才发激活。CP 滑窗也有 AllToAll | 对齐 8 rank 时钟，按组和序号关联每专家行数、索引与分组 GEMM 结束、计数等待、激活交换开始和完成。若早到的 rank 等得久而最后到达后的剩余时长稳定，优先建模到达偏斜 |
| 分块 loss 与重算 | [默认 8 块](https://github.com/pytorch/torchtitan/blob/v0.3.0/torchtitan/components/loss.py#L609-L614)使单卡 4096 token 分为 8 次 512 token 的头部计算和反传。[FSDP 路径](https://github.com/pytorch/torchtitan/blob/v0.3.0/torchtitan/components/loss.py#L724-L777)保持权重展开并到最后一块才同步梯度。[FullAC](https://github.com/pytorch/torchtitan/blob/v0.3.0/torchtitan/distributed/activation_checkpoint.py#L152-L182)包裹 decoder 层 | 核对每块头部 GEMM、交叉熵、梯度累加与同步次数。不能把头部重算一遍，也不能将头部归约乘 8。固定层数只改分块数，比较峰值与时长 |
| 单层预取 | 随仓 `extensions/torchtitan/distributed/fsdp.py` 第 274–308 行有 embedding、block 和 head 间的显式前后向预取。[同构模型](../../supernode_sim/case_studies/weak_scaling/performance.py#L192-L198)单层时 AG 预取收益恒为零 | 按同卡 AG 与计算区间交集核实。单层也有重叠机会，不能把所有重叠都解释成 EP |
| 训练日志和同步 | [计时脚本](../../ascend950_titan/titan_recipe.py#L108-L149)在计时前同步，结束同步在计时内，写 JSONL 在计时外。每步日志会触发[指标归约及取值](https://github.com/pytorch/torchtitan/blob/v0.3.0/torchtitan/trainer.py#L939-L1010)。末尾同步包含本步设备工作，不能把等待时间再加一次 | 同输入、同总步数比较开关 profiler，随后独立降低日志频率。先让 wall 采集与逐步 loss 断言解耦。测连续吞吐时在整个窗口两端同步，取各 rank 整段 wall 的最大值除以步数 |

## 五、仿真如何修改

1. 区分专家组的**跨卡字节**与**本地服务时间**。即使前者为零，仍按实测次数给参数准备、打包和单卡复制建阶段。显存使用各缓冲的存活区间。
2. 逐个优化器实现和分片大小替换原 Adam 费用，另列裁剪、路由统计和梯度处理。先扣除已计的工作，区分不可重叠的顺序操作与并发操作。
3. 以真实的 EP 计数和变长 split、CP 层角色、FSDP 预取为依赖，分离通信等待与传输。按无 profiler 的慢卡 wall 验整步，按同 rank 设备时间线验分项。不要给全局带宽或整步再乘一个框架系数。
