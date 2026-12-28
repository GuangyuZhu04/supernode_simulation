# DeepSeek-V4.1-Flash 单机训练与校准手册

[训练工具首页](README.md) · [单机环境](env/README.md) · [选择权重来源](#选择权重来源) · [解读报告](#解读报告与跨负载验证) · [资料与排错](#资料与排错)

在一台 4 卡或 8 卡 Ascend 950 服务器上运行 TorchTitan，采集训练步，再用相同层数、卡数和序列长度生成仿真时间线。**已有权重、无权重且离线、无权重但可联网**三种服务器共用一个入口。默认运行 8 卡、前 1 层、每卡 2,048 token、8 个优化步。先用下面的单层配置验证机器。

**验证范围**　已做 CPU 权重解码抽样、小分片 DCP 读回、配置与分片头核对、仿真和合成 trace 联调。单机裁层配方尚未在 Ascend 950 上实测。文中容量为预算，示例时间线不代表设备性能。官方[完整训练配方](https://github.com/hicann/cann-recipes-train/blob/master/llm_pretrain/deepseek_v4_1/README.md)使用 16 机 128 卡。

## 打包与离线预览

有本仓完整检出时直接进入 `ascend950_titan/`。仅复制脚本时先在开发机执行 `python tools/package.py`，将生成的 `outputs/ascend950_titan.tar.gz` 和同名 `.sha256` 文件传到各服务器，执行以下命令。包内带有本仓所需的两个仿真模块、模板、固定版本 TorchTitan-NPU 源码、离线报告页面和小语料。打包使用文件白名单，不含服务器数据、模型、日志或镜像。

```bash
sha256sum -c ascend950_titan.tar.gz.sha256
tar -xzf ascend950_titan.tar.gz
cd a5/ascend950_titan
```

普通电脑上用 Python 3.11+ 即可先看输出，无需安装 torch。

```bash
python run.py plan --layers 1
python run.py demo --out outputs/demo
```

打开 `outputs/demo/fit/report.html`。这里的设备事件、loss、显存和吞吐均为合成数据。每次运行使用新目录，省略 `--out` 会按时间命名。

## 准备 Linux ARM 环境

目标环境为 Ascend HDK 25.1.RC2、CANN 9.3.0、Python 3.12、PyTorch / torch-npu 2.14.0、TorchTitan 0.3.0。使用[官方配套镜像](https://cann-ai.obs.cn-north-4.myhuaweicloud.com/cann-quantization/deepseek_train/dsv4_1_flash_torchtitan_a5_cann_master_newest_1116.tar.xz)。驱动和 Docker 需在宿主机就绪。正常启动不执行 git clone 或 pip install。

```bash
npu-smi info
bash env/container.sh fetch       # 已有离线镜像归档时跳过
bash env/container.sh load        # 已导入镜像时跳过
export DEVICES=0,1,2,3,4,5,6,7
bash env/container.sh check --min-devices 8
```

离线导入可设置 `IMAGE_ARCHIVE=/实际路径/镜像.tar.xz`。若有可信 SHA-256，可设置 `IMAGE_SHA256`，否则镜像只按公开的文件大小检查并打印本地摘要。四卡时设置 `DEVICES=0,1,2,3`，检查用 `--min-devices 4`，训练命令增加 `--cards 4`。已有集群容器时在目录里运行 `source env/activate.sh`，之后直接用 `python3 run.py ...`。设备、权限、挂载和许可见[环境说明](env/README.md)。

## 选择权重来源

以下三条均在宿主机的 `ascend950_titan/` 执行。容器启动时自动激活环境，结束后结果保存在宿主机。训练参数按容器内路径填写。

### A　已有本地权重，完全离线

假设宿主机已有 `/data/models/DeepSeek-V4.1-Flash/`。挂载上级目录也适用于保留了相对软链接的 HF 缓存，需让链接目标在容器中可见。

```bash
DATA_DIR=/data/models bash env/container.sh run python3 run.py all \
  --local-weights /data/DeepSeek-V4.1-Flash --offline --out outputs/local-1L
```

- 接受 DeepSeek 原生 HF 张量名的完整 FP8/MXFP4、已转 BF16 或已有足够层数的 BF16 前缀。输入目录包含 `config.json`、`model.safetensors.index.json` 和所需分片，也支持单文件 `model.safetensors`。词表需有 `tokenizer.json`、`tokenizer_config.json`，允许 `--tokenizer-path /data/tokenizer` 单独指定。
- 脚本按分片头判断实际精度，校验所需张量的名称、形状、类型、长度和量化比例。在运行目录的 `local-hf/` 写筛选后的索引、配置和软链接，源目录保持只读。只读取所选分片，不复制整模型，不要求本工具的校验记录。此模式不重算用户分片的整文件哈希，也无法证明来源。请使用可信权重并保持源目录可读。
- 原始量化权重使用 TorchTitan-NPU 的量化 HF reader 按需反量化，BF16 使用普通 HF reader。不支持 GGUF、推理框架重排后的自定义格式或任意 DCP 目录。缺文件、错模型或不兼容的 dtype 会报错，不会转去下载或随机初始化。

### B　无权重，也不联网

```bash
bash env/container.sh run python3 run.py all --random-init --offline --out outputs/random-1L
```

此模式保留相同宽度、专家数、反向与 AdamW 更新，使用随机参数和内置 UTF-8 字节编码，跳过权重和 tokenizer 下载。适合检查启动、显存、通信和 profiler。输入分布和路由可能与预训练模型不同，请单独分析。每个运行目录的 `run.json` 和报告顶部都会标明初始化方式。

### C　无权重，可以下载

```bash
bash env/container.sh run python3 run.py all --layers 1 --out outputs/hf-1L
```

默认在 `weights/raw/` 断点续传并核对 SHA-256，在 `weights/bf16-1/` 用 CPU 分块还原，再用 TorchTitan HF 检查点加载。原始权重固定到 [deepseek-ai/DeepSeek-V4.1-Flash 的版本 314113f8](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/tree/314113f8a7dadb388215396ba5fbee2c610a04d6)。首层仅需第 2、3、43 号分片及配置、词表、索引、许可。原生 FP32 的 mHC、sink 和偏置保留精度。已有转换结果时校验后复用。可通过 `--endpoint` 指定兼容镜像站，仍须通过[固定校验清单](tools/weights_manifest.json)。

| 前 N 层 | 下载 GiB | 转换后 GiB | 8 卡每卡状态估算 GiB | 覆盖的文本层，编号从 0 开始 |
|---:|---:|---:|---:|---|
| 1 | 9.36 | 28.09 | 28.09 | 层 0，滑窗和 MoE |
| 2 | 16.24 | 53.71 | 53.71 | 加层 1，关闭 Engram |
| 3 | 23.14 | 79.35 | 79.35 | 加层 2，包含压缩 KV 和索引器 |
| 4 | 30.02 | 104.97 | 104.96 | 加层 3，复用层 2 的压缩状态 |

单层转换建议预留至少 45 GiB 磁盘，trace 和可选保存的 checkpoint 另计。状态估算按每个参数 FP32 主权重、梯度、Adam 一阶和二阶矩共 16 字节均分，4 卡时数值翻倍。激活、通信缓冲、AllGather、临时空间和碎片都在此之外。3、4 层可能超出单机显存，缩短序列只能降低其中一部分。脚本不自动缩宽、减专家或更换模型。

磁盘紧张时也可只下载原始子集，直接按 A 模式读取。下面的命令在已激活的容器内执行。

```bash
python3 run.py prepare --download-only --layers 1 --source weights/raw
python3 run.py profile --local-weights weights/raw --layers 1 --out outputs/direct-1L
```

联网机器也可用普通 Python 执行第一条，再将 `weights/raw` 复制到离线机。若离线机希望先用 CPU 转换，用 `python3 run.py prepare --offline --source weights/raw --assets weights/bf16-1`。只有这条固定版本的转换路径要求校验清单中列出的全部文件，其他 HF 快照请用 `--local-weights`。

## 分阶段运行与复现实验

下文均在激活后的容器内执行。用 `bash env/container.sh run` 可进入交互终端。

```bash
# 检查设备、训练配置、算子替换和下一词元数据，不启动多进程
python3 run.py validate --random-init
# 不开 profiler 的对照组
python3 run.py train --random-init --steps 8 --out outputs/baseline
# 已下载、转换的权重可直接复用。也可换成 --local-weights 或 --random-init
python3 run.py profile --assets weights/bf16-1 --profile-ranks all \
  --steps 12 --profile-start 5 --profile-count 6 --holdout 2 --out outputs/fit-1L
```

- `train`、`profile`、`validate` 不下载任何文件。默认读 `weights/bf16-N`，`--assets` 指向本工具带有 `reduced_checkpoint.json` 的转换目录。通过 `--text` 替换[本地演示语料](data/sample.txt)，使用可装入主机内存的 UTF-8 文本。各数据并行 rank 从错开的偏移读取，循环取满一行并右移生成标签。
- [训练配置](titan_recipe.py)使用官方 `deepseek_v4_1_flash_text`，构造后仅保留前 N 层。隐藏维度 5120，64 个 512 维注意力头，384 个路由专家、top-6 和 1 个共享专家，专家中间维度 2304，保留 mHC、embedding、终归一化和 LM head。排除视觉、Engram、MTP 和 DSpark。短前缀未覆盖第 20 层起的候选池，无法代表完整 40 层模型的训练质量。
- 使用 `torch.distributed.run` 启动 `torchtitan_npu.train`。FSDP 与 EP 均为卡数，TP/PP/CP 均为 1，标准 AllToAll、整层重算、eager、BF16 混合精度、FP32 梯度归约、AdamW，默认学习率 `1e-5`、种子 42。每卡单序列、不累积梯度。支持 `--seq-len` 512 至 4096 的 512 倍数。默认仅记录指标，`--save` 可在最后一步保存模型权重的 BF16 DCP，不保存优化器状态。
- 默认每卡记录训练指标，仅 rank 0 采集 CPU + NPU Level1 trace。可用 `--profile-ranks 0,2` 或 `all`。默认采集第 4 至 7 步，即窗口 [4, 8)，最后 1 步留出。采集会增加开销，每步也有设备同步。用不采集的对照组评估扰动。

## 解读报告与跨负载验证

| 相对运行目录的文件 | 用途 |
|---|---|
| `run.json`、`env.log`、`config.log`、`train.log` | 权重来源、数据摘要、模型与采集参数、启动命令、栈版本和训练日志 |
| `metrics.rank*.jsonl`、`fit/training.csv` | 各卡记录及全局 loss、梯度范数、最大显存、最慢卡步时、整机 tokens/s。单独 train 写 `training.json` |
| `traces/**/trace_view.json` | torch_npu 自动解析的原始 Chrome trace |
| `sim/operator_trace.html`、`sim/timeline.json`、`sim/result.json` | 离线仿真时间线、原始事件和计量明细 |
| **`fit/report.html`** | 交互切换步号和 rank，对照训练曲线、计算与通信占用、主要事件和验证误差 |
| `fit/steps.csv`、`fit/report.json`、`fit/calibration.json` | 分步记录、完整明细和独立拟合系数 |
| `fit/calibrated.trace.json`、`fit/projection.json` | 重新调度后的预测 trace、系数及验证误差，缺计算或通信样本时不生成 |

[仿真适配器](tools/simulate.py)用本仓的 `fidelity_trace` 和 `fidelity_trace_export` 输出 L1 代表卡时间线。专门计算 BF16 权重汇聚、FP32 梯度归约、EP 交换、整层重算、128 词元滑窗和可选压缩注意力。[950DT 参数](config/950dt.json)沿用本仓 950DT 参考速率并显式假定利用率、预取比例，可用 `--hardware` 替换。当前估计采用均衡路由、算力和带宽上界及聚合阶段，不展开每个 kernel，不含逐卡拥塞、编译或完整显存准入。仿真只估计时间和资源，loss 来自实测训练。

**同负载验证**　优先按同步边界 `TrainStep#N` 分步，退回 `ProfilerStep#N` 或 `Step#N`。同号采集 rank 中取最长一步。不跨 rank 混加内核时长，同类事件按时间并集计算，计算与通信取交集。各项以拟合步的实测值除以仿真值取中位数，报告最后若干步的 MAE 和 MAPE。独立倍率只用于各指标对照。预测 trace 会重新安排计算与通信，把重叠限制在可预取区间内，将未归类时间的中位数集中放在步尾。拟合值不保证优于基线。

**跨负载验证**　保持权重模式、硬件、采集 rank 和语料一致，先固定前一次的系数，再改变序列长度。第二次报告中的重新调度预测仅使用第一次的拟合步，第二次全部有效观测用于评估迁移误差。下方独立倍率表仍是本次运行的同负载结果。

```bash
python3 run.py profile --random-init --seq-len 1024 --profile-ranks all --out outputs/s1024
python3 run.py profile --random-init --seq-len 2048 --profile-ranks all \
  --calibration outputs/s1024 --out outputs/s2048
# 只预测另一配置，不启动训练
python3 run.py simulate --layers 2 --seq-len 2048 --calibration outputs/s1024 --out outputs/predict
```

**已有 trace**　无需重新训练。以下入口支持本仓 `training-fidelity` 的 L1–L4 和 `simulate --full-detail` 时间线，也可省略 `--sim` 只看采集结果。多场景用 `--case-id` 选 Chrome pid。离散仿真用 `--sim-rank npu0 --sim-step 0`。原始 JSON 或 gzip 的 `ts/dur` 默认按微秒读取，必要时设置 `--real-unit ns`。遇到无法识别的事件，先查看报告底部的分类计数和未知事件，再用 `--mapping` 提供含 `ignore`、`communication`、`compute` 正则的 JSON 文件。无边界且已裁为单独一步时用 `--single-step`，无法据此验证留出误差。

```bash
python3 tools/trace_fit.py --sim outputs/fit-1L/sim/timeline.json \
  --real outputs/fit-1L/traces --metrics outputs/fit-1L --holdout 2 --out outputs/recheck
python3 -m unittest discover -s tests -v
```

## 资料与排错

**单卡分离专家更新开销**　进入原训练环境，用 `python3 tools/probe_expert_step.py` 查看单层 48 个本地专家的形状和逻辑字节。用 `--npu 0 --experts 1` 检查可用性，再在空闲卡上用 `--npu 0 --experts 48` 测本地转换、梯度打包、除 1 与复制、梯度裁剪和 fused AdamW。完整测试仅参数、梯度和矩状态就需要约 25.31 GiB，另需临时空间。结果为独立同步的单卡耗时，不含分布式归约和 TorchTitan 训练调度。

官方[模型配置](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/config.json)、[TorchTitan-NPU 配方与限制](https://github.com/cann-framework/torchtitan-npu/blob/c787b59ed6e3bb33f8c85a4d28cac0c659606e39/examples/deepseek_v4_1/readme.md)、[CANN BF16 转换参考](https://github.com/hicann/cann-recipes-train/blob/master/llm_pretrain/deepseek_v4_1/utils/convert_bf16.py)、[TorchTitan 0.3.0](https://pypi.org/project/torchtitan/0.3.0/)。

- 若未生成 `trace_view.json`，检查 `train.log` 中 profiler 的采集 rank、绝对步窗口、解析报错和磁盘余量。保留原始 `*_ascend_pt` 目录，可在同一镜像内调用 `torch_npu.profiler.profiler.analyse` 离线解析后重跑 `tools/trace_fit.py`。
- 若加载原始量化权重缺少 MX 反量化算子，可将固定版本原始子集用 `prepare --offline` 转为 BF16。其他版本需先核对格式，勿绕过哈希检查。
- 若显存不足，先减到前 1 层，改用 8 卡，再缩短序列。若 HCCL 超时，核对可见卡数、驱动、设备权限和各 rank 日志。一份 `--out` 只装一次运行，避免 TorchTitan 自动从旧 checkpoint 恢复。
