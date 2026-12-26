# 05　读懂 TorchTitan 的一次训练更新

[01 整体架构](01-overview.md)　·　[02 训练多级架构](02-training-fidelity.md)　·　[03 实现方案](03-implementation.md)　·　[04 设计原理](04-design-rationale.md)　·　**TorchTitan 训练流程**

**一次训练步从取一批文本开始，到 AdamW 更新一次参数结束。** 每个位置用已有上下文预测下一个 token，交叉熵衡量预测偏差，反向传播计算各参数对偏差的影响，优化器据此更新参数。TorchTitan 负责把这个过程分配到多张卡上，并安排哪些数据在什么时候通信、保留或重算。

本文跟随 [ascend950_titan](../../ascend950_titan/README.md) 的默认训练配方。单机 8 卡，每卡 1 条 2,048 token 的序列，每步 16,384 个预测位置，训练 8 步。模型取 DeepSeek-V4.1-Flash 文本主干的**前 1 层**，保留原始宽度和专家数。想先看懂训练，读完下图和第 2 节即可。想把真机轨迹和仿真对上，再读第 3 至 5 节。

```mermaid
flowchart TD
    A["清梯度，取本卡文本和右移标签"] --> B["跨卡统计有效标签数"]
    B --> C["Embedding 与四路 mHC 残差"]
    C --> D["注意力读取上文"]
    D --> E["路由器为每个 token 选择 6 个专家"]
    E --> F["Dispatch 分发 → 专家计算 → Combine 送回"]
    E --> G["共享专家"]
    F --> H["合并结果，恢复残差"]
    G --> H
    H --> I["合并四路，归一化"]
    I --> J["分块执行输出投影、交叉熵和输出头反向"]
    J --> K["拼回隐藏状态梯度"]
    K --> L["重算所需激活，反向经过 MoE、注意力和 Embedding"]
    L --> M["梯度就绪后归约分片，完成梯度裁剪"]
    M --> N["AdamW 更新参数分片，推进学习率调度"]
    N --> O["记录本步指标，进入下一步"]
```

图示为单层的逻辑依赖。多层时先按层号正序前向，再逆序重算和反向。不同层的梯度通信可以与仍在执行的反向计算交叠。图中画成两支的专家计算表示数据依赖，是否在设备上同时执行要看实际流和时间线。

## 1. 先分清谁负责什么

| 部分 | 在当前工作区里的职责 | 从哪里读起 |
|---|---|---|
| 仿真 Skill | 选择训练、仿真和校准入口，解释计时与利用率 | [主 Skill](../../skills/supernode-modeling/SKILL.md)、[训练拟合](../../skills/supernode-modeling/references/training-fit.md) |
| 仓库实验脚本 | 确定卡数、层数、序列、权重、语料和采集范围，生成启动命令 | [run.py](../../ascend950_titan/run.py) 的 `main / make_spec / command` |
| TorchTitan 0.3.0 | 构建分布式并行组、模型、损失、数据加载器和优化器，运行训练循环 | [Trainer 初始化](https://github.com/pytorch/torchtitan/blob/v0.3.0/torchtitan/trainer.py#L288-L612)、[train_step 与 train](https://github.com/pytorch/torchtitan/blob/v0.3.0/torchtitan/trainer.py#L871-L1074) |
| TorchTitan-NPU | 接入 Ascend、DeepSeek-V4.1 模型、专家并行、FSDP2 和 NPU 算子 | [固定版本与环境](../../ascend950_titan/env/README.md)、[插件配置入口](https://github.com/cann-framework/torchtitan-npu/blob/c787b59ed6e3bb33f8c85a4d28cac0c659606e39/torchtitan_npu/models/deepseek_v4_1/config_registry.py#L259-L307) |
| 仓库减层配方 | 裁层、调整并行策略、替换数据加载器和 AdamW 参数组，在每步外侧加计时 | [titan_recipe.py](../../ascend950_titan/titan_recipe.py) 的 `flash_prefix / LocalText / TraceTrainer` |
| 仿真与轨迹工具 | 预测相同负载的时间，用采集数据检查计算、通信、重叠和步时 | [simulate.py](../../ascend950_titan/tools/simulate.py)、[trace_fit.py](../../ascend950_titan/tools/trace_fit.py)、[project.py](../../ascend950_titan/tools/project.py) |

[Skill 引用的两个 TorchTitan 仿真器](../../skills/supernode-modeling/references/zhanlu-training.md)用于参考训练图、计算与通信执行槽、工作量和存储生命周期。仓库实际训练由 `torch.distributed.run` 每卡启动一个 `torchtitan_npu.train` 进程，执行上表的配方。仿真只预测资源和时间，真实 loss 和梯度需要训练执行。

### 训练启动时只做一次的事

1. **固化实验输入。** [Workload](../../ascend950_titan/experiment.py) 支持 4 或 8 卡、前 1–4 层、512–4,096 的序长且为 512 的整数倍。`run.py` 将本次参数写进 `run.json`，用环境变量 `A5_RUN_SPEC` 将同一份配置交给每个进程。`--local-weights` 读取已有 HF 权重，`--assets` 指向已转换的前缀，`--random-init` 用随机权重和字节编码做流程验证。
2. **检查配方。** [validate_recipe.py](../../ascend950_titan/validate_recipe.py) 核对模型前缀、专家数、并行度、优化器、权重入口、NPU 替换和第一批标签。`run.py` 指定了 9 个覆盖模块，涉及 RMSNorm、RoPE、mHC、SwiGLU、注意力、索引和 token 分发。某个模块已加载不等于每层都会执行它。
3. **创建每卡的模型。** `flash_prefix()` 从官方 40 层文本配方截取前缀，关闭 Engram，保留 embedding、mHC、注意力、MoE、末端归一化和输出头。Trainer 先在 meta 设备建立模型结构，再应用并行布局、整层激活检查点和 FSDP2 分片，随后分配实际存储并初始化。这里采用 eager 执行，关闭模型编译。
4. **绑定训练组件。** 把输出头交给分块损失组件，构建优化器、学习率调度器、数据加载器和检查点管理器。`Trainer.train()` 先按配置加载权重，再进入循环。指定权重加载失败会报错，随机初始化需要显式选择。

## 2. 跟着一个 token 走完一次更新

### 2.1 数据和监督信号从哪里来

以分词后的四个 token 为例，下面用中文词语代指 token ID，便于看清标签的错位关系。

| 位置 | 0 | 1 | 2 |
|---|---|---|---|
| 输入 | 今天 | 天气 | 很 |
| 要预测的标签 | 天气 | 很 | 好 |

模型在位置 2 能看到“今天、天气、很”，该位置的目标是“好”。训练时一整行的位置可以并行计算，因果注意力限制每个位置能看见的上下文。

[LocalText.__iter__()](../../ascend950_titan/titan_recipe.py) 每次取 2,049 个连续 ID，前 2,048 个做输入，后 2,048 个做标签，位置从 0 到 2,047。各 rank 从不同偏移开始，每步向前移动 16,384 个 ID，语料不够就循环。默认没有额外加入 BOS/EOS。短语料会重复，同一批中的预测位置不保证都来自不同文本。

`Trainer.train_step()` 先清理上步梯度，统计未被忽略的标签，在数据并行组求和得到 `global_valid_tokens`。本例分母为 16,384。每卡把本地交叉熵之和除以这个全局分母，跨卡合并后得到全局平均意义下的梯度。插件关闭 FSDP 的自动梯度除法，不能再机械地除一次卡数。

### 2.2 前向如何把 token 变成预测

| 经过的模块 | 默认单卡的逻辑数据 | 做了什么 |
|---|---|---|
| Embedding | `[1, 2048] → [1, 2048, 5120]` | 每个 ID 查到一个 5,120 维向量 |
| mHC 残差 | `[1, 2048, 4, 5120]` | 保留四路状态。进注意力和 MoE 前分别混合成一路，子层输出再写回四路 |
| 注意力 | 64 个查询头，每头 512 维 | 经低秩 Q 投影、共享 KV、部分旋转位置编码、滑窗注意力和分组输出投影，回到 5,120 维 |
| MoE | 每 token 选 6 个路由专家，另有 1 个共享专家 | 按专家重排，发送到拥有专家权重的卡上计算，再送回原 token 所在卡，合并两条分支 |
| 主干末端 | `[1, 2048, 5120]` | 合并四路残差并归一化，交给分块损失组件 |
| 输出头 | 默认每块 `[1, 256, 129280]` 的词表分数 | 用每个位置的分数和正确标签计算交叉熵，分块释放大张量 |

这里的注意力采用低秩和分组投影，不能把隐藏维度简单当成查询头数乘头维度。前两层以 128 token 滑窗为主。裁到 3 层时，原第 2 层开始构造压缩 KV 和索引。裁到 4 层时，第 3 层复用前层的压缩状态，仍需执行本层的查询、滑窗注意力和输出投影。层号从 0 开始，因此拿单层时间乘 4 会忽略层间差别，还会多算首尾模块。

源码可对照 [模型主循环和单层前向](https://github.com/cann-framework/torchtitan-npu/blob/c787b59ed6e3bb33f8c85a4d28cac0c659606e39/torchtitan_npu/models/deepseek_v4_1/model.py)与[注意力实现](https://github.com/cann-framework/torchtitan-npu/blob/c787b59ed6e3bb33f8c85a4d28cac0c659606e39/torchtitan_npu/models/deepseek_v4_1/attention.py#L273-L353)。

### 2.3 为什么还没做主干反向，就看到了输出层反向

[ChunkedLossWrapper](https://github.com/pytorch/torchtitan/blob/v0.3.0/torchtitan/components/loss.py#L609-L787) 默认沿序列维切 8 块。2,048 个位置分成 8 组，每组 256 个。这样同一时刻只需处理一块词表分数。按 BF16 分数估算，单个 logits 张量从 505 MiB 缩小到约 63.1 MiB，实际峰值还包括损失计算、类型转换和梯度等。

```text
主干隐藏状态
    ├─ 第 1 块 → 输出投影 → 交叉熵 → 本块反向 → 保存该段隐藏状态梯度
    ├─ 第 2 块 → 输出投影 → 交叉熵 → 本块反向 → 保存该段隐藏状态梯度
    └─ ……依次处理到第 8 块，累积输出头参数梯度
                               ↓
                 按原序列位置拼回隐藏状态梯度
                               ↓
                 外层 loss.backward() 继续主干反向
```

分块循环在输出头受 FSDP 管理时尽量复用已经聚合的权重，并将梯度同步推迟到最后一块。**切 8 块只是在一批样本内节省显存，最终仍只更新一次参数。** 本配方的梯度累积次数为 1。

### 2.4 反向、重算和更新有什么区别

- **重算恢复中间值。** FullAC 在前向少存部分中间激活，反向到达该层时按需重做前向操作，以计算换显存。重算使用同一批输入和同一版参数，不增加有效训练 token，也不会额外执行一次 AdamW。
- **反向计算梯度。** 以线性层 `Y=XW` 为例，`dX=dY·Wᵀ` 传给上一层，`dW=Xᵀ·dY` 留给优化器。MoE 的输出梯度要沿原路由送到专家卡上，算出专家梯度后再把输入梯度送回。稠密梯度就绪时，FSDP2 可开始归约和分片。
- **更新改变参数。** 梯度裁剪根据范数限制过大的更新。AdamW 用梯度更新一阶矩、二阶矩和本卡负责的参数，再推进学习率调度。配方重新建立 AdamW 参数组，设定学习率 `1e-5`、`eps=1e-6`，默认 8 步中的前 2 步为预热。下一步的输入才会使用更新后的权重。

结合前面讨论的 shape，可以直接看本配方的输出头。每块前向矩阵乘法的 `(M,N,K)` 为 `(256,129280,5120)`，输入梯度为 `(256,5120,129280)`，权重梯度为 `(5120,129280,256)`。三者逻辑乘加量相同，归约长度和输出块数差别很大。这里列的是逻辑矩阵，具体内核还要核对分块、转置、精度和融合实现。详见[正反向形状对照](04-design-rationale.md)。

## 3. 八张卡到底如何协作

同一张卡有三个身份。它处理自己的一行文本，持有一部分稠密参数，还持有一部分路由专家。把这三个身份分开，就能理解训练中的通信。

| 视角 | 默认 8 卡如何分工 | 什么时候跨卡 |
|---|---|---|
| 样本 | 每个 rank 有一条完整序列，全局 batch 为 8 | 统计有效 token、梯度范数和全局指标时需要归并信息 |
| 稠密参数 | FSDP2 将状态分在 8 张卡上。FP32 常驻参数，BF16 混合精度计算，FP32 归约 | 用一层前通过 AllGather（AG）取齐该组权重，前向后重新分片。反向按需再次取齐，梯度经 ReduceScatter（RS）归约后各留一份 |
| 路由专家 | EP=8，把 384 个专家分到 8 张卡，每卡 48 个 | Dispatch 把输入送到专家持有者，Combine 把结果送回。反向沿对应关系传递梯度 |
| 其他并行维度 | 张量并行 TP、流水并行 PP、上下文并行 CP 和外层副本数都为 1 | 此配置没有这些维度引入的额外跨卡流量 |

**FSDP=8 与 EP=8 复用同一组物理卡。** 在这个布局中，专家进一步做 FSDP 分片的组大小为 `8/8=1`。专家权重无需跨 8 卡重新聚合，专家梯度也没有相应的跨卡 RS。类型转换、打包、复制、裁剪和优化器更新仍会访问本地专家张量。

### 一个 token 的六条去向

假设 rank 0 的一个 token 选中的 6 个专家分布在本卡以及 rank 2、5、7 上。下图用两个远端代表其余目标卡，路由仅作示意。

```sequenceDiagram
    participant S as rank 0 的路由器
    participant A as 本卡专家
    participant B as rank 2 的专家
    participant C as 其他目标卡
    S->>S: 从 384 个专家选出 6 个
    S->>B: 交换每个专家的接收行数
    S->>C: 交换每个专家的接收行数
    S->>A: 本地重排
    S->>B: Dispatch 发送激活
    S->>C: Dispatch 发送激活
    A-->>S: 本地专家输出
    B-->>S: Combine 返回输出
    C-->>S: Combine 返回输出
    S->>S: 恢复 token 顺序，合并路由与共享专家结果
```

标准 EP 路径先交换 token 计数，生成每个对端的收发长度，再交换激活并按本地专家分组。专家内部执行门控与上投影、SwiGLU 和下投影。每卡原始输入产生 `2048 × 6 = 12288` 条路由分配，其中包含发给本卡的行。**每卡实际收到多少行由整组路由共同决定**。即使卡上都放了 48 个专家，也可能有的卡先算完，等待较忙的卡返回结果。

本例采用标准 AllToAll 后端。一次逻辑 Dispatch 可以包含计数、同步、激活或分数交换。看到多条 HCCL 事件时，先核对通信组和载荷，不能按事件数量反推执行了多少层。

## 4. 看日志时如何还原这一步

[TraceTrainer.train_step()](../../ascend950_titan/titan_recipe.py) 在进入计时前先做一次设备同步，随后以 `TrainStep#N` 包住父类训练步和结束同步。这样会等本步排队的优化器任务完成。JSONL 写盘、循环外的检查点保存和 trace 解析不在该标记中。真实训练的默认采集窗口为第 4、5、6、7 步，默认只采 rank 0，最后一个采集步留作验证。

| 问题 | 先打开哪个文件 | 怎么读 |
|---|---|---|
| 跑的是哪套模型和权重 | `run.json`、`config.log`、`env.log` | 核对层数、序长、权重初始化方式、版本、采集范围和并行配置 |
| 整机每步多久 | `metrics.rank*.jsonl`，汇总后为 `training.json` 或 `fit/training.csv` | 同一步取全体 rank 中最长墙钟时间，整机吞吐为全局有效 token 除以该时间 |
| 某一步由哪些操作构成 | `traces/**/trace_view.json`、`fit/steps.csv` | 按同一步标记，选择已采集 rank 中墙钟最长的一条。计算和通信各求区间并集，重叠只算一次 |
| 预测哪里偏了 | `sim/result.json`、`fit/report.html`、`fit/projection.json` | 依次核对计算、通信、重叠、未分类时间和留出步误差。未分类时间还可能含主机调度、同步或漏分的内核 |

**用合成演示读一次第 4 步。** `demo` 为 8 卡写入指标，但只为 rank 0 和 1 生成示例 trace。`fit/training.csv` 中最慢的是 rank 7，用时 94 ms。`fit/steps.csv` 里代表已采集卡的是 rank 1，计算 65 ms、通信 21 ms、重叠 5 ms、未分类 7 ms，得到 `65 + 21 − 5 + 7 = 88 ms`。这两个数字描述不同的 rank 范围。判断谁拖慢全局时，应采集相关卡，必要时使用 `--profile-ranks all` 并与无 profiler 的训练对照。

## 5. TorchTitan 训练与五级仿真的对照

| TorchTitan 真正执行的事情 | `ascend950_titan` 自带的 L1 适配器 | 需要更细时使用什么 |
|---|---|---|
| 分角色前向、重算、dX、dW 和分块损失 | 按稠密与共享、注意力、路由专家、Adam 四族估时。主干 GEMM 计重算，输出头另按正常前反向计费 | `operator_model` 按形状与阶段计时。真实异构层和分块输出头需要显式结构对齐 |
| 稠密 AG/RS、专家路由与反向交换 | 每层将前向、重算、反向折算为六次 EP 逻辑传输。只给稠密 AG 和稠密计算设置预取重叠 | `--mgraph` 研究按层预取和跨卡到达偏差，训练 DAG 描述通信桶、多流和端口 |
| 专家行数偏斜、局部打包、裁剪、优化器 | 均衡代表卡，Adam 使用聚合工作量，不能单独还原每一次格式转换或主机等待 | 逐卡 trace、[专家分片探针](../../ascend950_titan/tools/probe_expert_step.py)及[框架差异分析](../training-fidelity/issue5-framework.md) |
| 模型能否加载和完成一步 | 只给状态预算，`capacity_checked=false` | 以实际设备峰值、临时区和分配记录验证容量 |

[专用适配器](../../ascend950_titan/tools/simulate.py) 按 [950DT 假设参数](../../ascend950_titan/config/950dt.json) 直接计算 BF16 等价阶段，并复用分级引擎的轨迹导出。它没有调用通用 `training-fidelity` 的全局调度器。通用 L1–L4 的结果也可交给 `trace_fit.py` 对照，前提是两端工作量与时间边界一致。[Issue #5](../training-fidelity/issue5-round2.md) 的 CP=2 和按原层号选层，与本地 CP=1、只取前缀的配方不同。

### 本地快速体验

在仓库根目录运行下列 PowerShell 命令。两条都不需要 NPU，也不会启动真实训练或下载权重。

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -X utf8 ascend950_titan/run.py plan --layers 1
& $py -X utf8 ascend950_titan/run.py demo --layers 1 --cards 8 --seq-len 2048
```

第一条预览配置和启动命令。第二条在新建运行目录下生成 `fit/report.html`，可切换步号和 rank 对照。`demo` 中的 loss、设备事件与步时均为合成数据。

真机使用[单机环境与运行说明](../../ascend950_titan/README.md)。`validate` 检查设备和配方，`train` 执行无 profiler 的基线，`profile` 在启动训练前生成专用 L1 预测，训练后对照采集数据，`all` 还可按所选方式准备权重。`--save` 最后保存 BF16 模型权重，不包含优化器状态。这里的保存与训练期间节约激活显存的 FullAC 用途不同。

**源码速读顺序**　先读 [run.py 的 main](../../ascend950_titan/run.py)，再读 [flash_prefix、LocalText 和 TraceTrainer](../../ascend950_titan/titan_recipe.py)，最后看上游 [train_step](https://github.com/pytorch/torchtitan/blob/v0.3.0/torchtitan/trainer.py#L871-L951) 和 [分块损失](https://github.com/pytorch/torchtitan/blob/v0.3.0/torchtitan/components/loss.py#L723-L787)。需要追到 NPU 实现时，在[随仓固定源码包](../../ascend950_titan/env/torchtitan-npu-c787b59e.tgz)内从 `torchtitan_npu/models/deepseek_v4_1/` 的 `model.py` 和 `parallelize.py` 开始。
