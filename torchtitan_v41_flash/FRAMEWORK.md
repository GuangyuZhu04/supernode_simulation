# TorchTitan 框架代码如何进入仿真

[framework.py](framework.py) 的 `work` 仅从层号、序长、重算和执行假设推导工作量，`inputs` 接入主仓 L4 算子，`fit` 仅用首轮分项，`predict` 生成单卡分解。源代码按[随仓 TorchTitan-NPU 包](../ascend950_titan/env/README.md)的 `c787b59e` 核对。下文包内路径省略 `torchtitan_npu/`。服务器选层、CP=2 和关重算的覆盖配置以 [Issue #5](data/SOURCES.md) 为准。

## 层与前后向

几何依据为[随仓 TorchTitan-NPU 源码包](../ascend950_titan/env/README.md) `c787b59e` 中 `torchtitan_npu/models/deepseek_v4_1/` 的 `__init__.py`、`model.py`、`attention.py`、`compressor.py` 和 `indexer.py`。[前缀适配器](../ascend950_titan/tools/simulate.py)提供参数清点思路。本例保留服务器原层号和 CP=2，不直接套用随仓 CP=1 的前缀训练入口。文本裁层，关闭 Engram，无视觉分支。隐藏维 5120，词表 129280，64 个 512 维头，低秩 Q/O 为 1280/1024，分 8 组。每层 384 个路由专家，另有 1 个共享专家，FFN 中间维 2304，Top-6。

| 原层号 | 角色 | 压缩比 | 本层计费 |
|---|---|---:|---|
| 0 | Window | 无 | 128 token 因果滑窗 |
| 2 | Full | 2 | 滑窗、压缩 KV、索引投影和打分、稀疏注意力 |
| 3 | Reuse | 2 | 滑窗和稀疏注意力，复用 2 的 KV 和索引 |
| 20 | Full | 1 | 生成 KV 与索引，配置中为候选源 |
| 24 | Reindex | 1 | 复用 20 的 KV 和索引键，重新做查询投影与打分 |

对完整序列中 t=1…S 的位置，滑窗计 min(t,128) 对。有压缩分支时另计 min(⌊t/r⌋,512) 对。Full 和 Reindex 还要对 ⌊t/r⌋ 个键打分，索引为 32×128 维。配置候选上限 2048×8 大于本例序长，不计剪枝收益。没有服务器内核证据可以确认实际候选池路径。按每条序列为单文档、CP 均分估算，打包边界可能减少有效对数。

令 p = 3 + 是否重算。普通投影每权重每 token 算 2p FLOPs，滑窗和稀疏每对计 4p × 64 × 512 FLOPs。索引输入已 detach，投影不计 dX，索引键按压缩后长度投影。索引打分按含重算的前向与选中键的分数梯度估算。各层相加除以 CP，得到单卡逻辑注意力工作量。

## 从代码到工作量

设 L 为裁层数，S 为完整序长，T = S/2 为单卡 token，f = 1 + 是否开启 FullAC。投影工作按 f + 2 个前向等价阶段算，通信和向量近似使用 f + 1 次遍历。后者包含一次反向。实际反向内的算子数和时长可能与前向不同。

### 1. 输出头、分块 loss 和重算

- `models/deepseek_v4_1/config_registry.py` 中 `_make_trainer_config` 选用标准 EP、ChunkedLossWrapper、FullAC 和 doc_chunk。上游 [FullAC](https://github.com/pytorch/torchtitan/blob/v0.3.0/torchtitan/distributed/activation_checkpoint.py#L152-L182) 包裹 decoder。[分块 loss](https://github.com/pytorch/torchtitan/blob/v0.3.0/torchtitan/components/loss.py#L607-L790) 默认 C=8，服务器块数未确认。
- 按 T/C 作为每块行数，调用主仓 `linear_axes` 和 `KernelEstimator.gemm`，分别计算一次前向、输入梯度与权重梯度，再乘 C。每块 CE 使用 FP32 logits。头部权重跨块保持展开，末块同步一次。不会按 C 倍计算头部归约，也不因 decoder 重算而再次执行 loss。
- [2] 8192 下每块 512 行，共 24 个逻辑头部 GEMM。三种阶段的 L4 原始时间分别为 26.86、25.18、49.02 ms，合计 101.06 ms。按首轮 Σ头部实测 / Σ分块 L4 校正后为 43.51 ms。`head_forward_ms`、`head_dgrad_ms`、`head_wgrad_ms` 是校正前数值，`head_ms` 才进入计算合计。
- BF16 logits、FP32 logits 和 FP32 隐状态梯度容量分别为 2(T/C)V、4(T/C)V、4TH 字节，V 为词表大小，H 为隐藏维。缺少同时存活证据，仅列出张量大小。

### 2. 稠密 FSDP2、专家与 AdamW

[训练配方](../ascend950_titan/titan_recipe.py)指定 FP32 常驻、BF16 工作权重、FP32 归约、前向后重新分片、关闭编译、显式重建 AdamW 参数组。[启动入口](../ascend950_titan/run.py)列出启用的 NPU override。`extensions/torchtitan/distributed/fsdp.py` 将 embedding、每个 decoder、末端 norm+head 分成 L+2 个稠密单元。按每单元两次 BF16 AG、一次 FP32 RS 估计，前后向各 L+1 条预取边。实际末组 AG 时机受 norm 和 loss 的权重展开影响，次数仍属近似。

专家分片子组宽为 4×2×1/8 = 1，跨卡专家权重 AG/RS 字节为零。每层每卡的 48 个专家仍由 FSDP 管理，三个大张量共 N = 3×48×2304×5120 = 1,698,693,120 个元素。参见[本地处理源码分析](../docs/training-fidelity/issue5-framework.md)及包内 `patches/torch/distributed/fsdp/__init__.py` 的单卡路径。默认按下表进行逻辑记账。

| 工序 | 字节/元素 | 次数与边界 |
|---|---:|---|
| BF16 权重准备 | 20 | 前后各一次，转换 6 B、复制 4 B，反向准备可供重算共用 |
| 梯度打包 | 6 | BF16 读、FP32 写 |
| 除以 1 | 8 | 假设单独执行 FP32 读写，copy_only 对照省去此项 |
| 本地复制 | 8 | 只把本地 FP32 复制计一次 |
| 裁剪 | 12 | 求范数读一遍，再读写一遍 |
| 合计 | 54 | 每层每卡 91.73 GB，不含 AdamW |

用首轮单层、双层的向量族均值 V₁、V₂ 标定每层 V₂−V₁ = 60.75 ms，折算每逻辑 GB 0.66227 ms。其余向量族按 (2V₁−V₂) × S/8192 估计。该斜率包含其他随层数增长的工作，无法唯一归因到上述五项。表中每一项的字节都没有额外重复加时。

AdamW 按 28 B × 本卡持有参数量清点更新量，以首轮总逻辑字节除以总核时长得到 316.668 GB/s。Top-6 影响路由工作，更新仍按整张量计。仅 Adam 对照使用 `operator_model.adam_effective_Bps` 重跑 L4 并保留 GQA 代理库存。新版与 V1 均按 Flash 实际几何替换 Adam 服务一次，保留其他算子的 HBM 设置。

### 3. mHC、归一化与专家核

`models/deepseek_v4_1/model.py` 每层有两组 HcPre/HcPost，`mhc.py` 采用 4 个分支、24 个混合系数和 20 轮 Sinkhorn。以 4TH × [2L(f+1)+2] 作为 mHC 工作尺度，最后的分支折叠只计前反各一次。归一化按每层 T(2H+1280+512) 加 Full 层的 (T/r)(512+128) 元素计量，乘 f+1，再加末尾 2TH。两项各用首轮核累计与工作尺度总和之比标定，未单独叠加每轮 Sinkhorn 耗时。

L4 的分组专家、共享专家与 router 取 `calls × service_s`，关重算时去除对应阶段。用首轮 routed、shared 两个族分别缩放分组专家和共享加 router 服务，router 的实测分类没有独立核实。`override/common/swiglu_group/ascendc.py` 对应每层 3(f+2) 个分组矩阵乘。注意力工作量按首轮等效率 224.142 TFLOP/s 换算。首轮 embedding 和其他核的均值按 S/8192 缩放。

第一轮十个非通信核族累计总和高于 Computing 并集。按四组各自差额除以层数后取均值，每层扣 12.11125 ms。该项混合了核重叠、分类和统计窗口的差别，不能解释为某个具体的重叠区间。新版不再使用 V1 的两项计算净差。

### 4. EP、CP 与通信暴露

**EP**。`patches/torchtitan/models/common/moe.py` 配置 absorb_router_scores。`override/common/token_dispatcher.py` 的标准路径按以下依赖执行。

```text
permute → no_grad 计数交换 → wait_tensor → 两次阻塞取回 CPU split
        → 激活交换 → 路由分数交换 → reroute → 本地专家 → combine
```

`patches/torchtitan/models/common/token_dispatcher.py` 的 `_sync_token_count_exchange` 包含两次阻塞拷贝。每层有 f 次计数交换、2f 次 split 拷贝、f+1 次分数交换和 2(f+1) 次激活交换，共 4f+3 次 EP 逻辑通信。计数按 384×8 B，分数按 T×6×4 B，激活按 T×6×5120×2 B 估算，每项发送量乘 7/8。没有独立的阻塞时延测量，记录依赖和次数，不再虚加同步时间。

**CP**。`models/deepseek_v4/context_parallel.py` 包含 V4.1 的转换器、滑窗和压缩输入交换。结合 `cp_layout.py`、`metadata.py` 与 `deepseek_v4_1/indexer.py`，单文档 CP2 每个边界只交换 127 个 KV，双卡平均每次 127×512×2/2 B。Full 额外还原平坦输入，单文档对齐时记一次调用、零远端有效载荷。各压缩层复制 (T/r)×512 个键元素，Full 和 Reindex 再复制 (T/r)×128 个索引键元素。按 BF16 和一次反向通信估算，实际 dtype 与融合边界需核对。每次遍历 Window、Full、Reuse、Reindex 分别有 1、4、2、3 条逻辑通信。

**从字节到暴露时间**。AG、RS、EP 以首轮 rank0 报告等效速率的调和均值分配相对权重，CP 用基线有效 SU 带宽。每项权重取字节除以速率，加调用数 × log₂(组宽) × RTT/2。按首轮 Σ(暴露+重叠) / Σ原始权重统一缩放。端点速率可能已含启动与等待，RTT 仅用来表达调用次数的相对影响，不能反推出独立物理链路时间。重叠候选取有预取前驱的 AG 和 EP 激活服务，按首轮总重叠占比标定，以通信总时长和扣除 Adam 的计算时长为上限。

### 5. 步时和显存边界

通信暴露 = 通信 − 重叠。Stage = Computing + 暴露 + 首轮平均 Free 19.29 ms。用 Stage 近似无采集慢卡 wall，不拟合两者偏移。训练配方计时前同步在窗口外，末尾同步只排空已有工作，JSONL 写入在计时后。没有独立证据把 Free 全部归因到 Python 或 split 拷贝。

FullAC 峰值沿用 16 B/持有参数（FP32 参数、梯度和两份矩）加首轮平均峰值减状态的 14.30 GiB。不叠加旧工作区或所有临时量。AC-off 峰值不估计。未采集逐 rank 专家行数、真实 split、各流就绪时间及缓冲生存期，本例适合检查工作量与同栈步时，不能独立证明热点卡、端口拥塞或实际优化收益。


<!-- provenance: supernode-modeling/v1/ec94c86babf75bcea4336948c2597ee5 -->
