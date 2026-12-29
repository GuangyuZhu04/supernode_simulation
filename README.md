# 超节点通信与资源需求建模

![Supernode Modeling · 从计算节点、超节点互联到算子执行时间线](docs/images/supernode-modeling.png)

`supernode_sim` 用于评估大模型训练和推理的资源需求。给定模型、负载和集群配置，就能估算所需卡数与显存，定位拖慢执行的通信环节。配套的 [supernode-modeling Skill](docs/guides/skill.md) 可以把自然语言需求转成可复跑的配置，并解释仿真结果。

## 主要功能

| 功能 | 可以回答的问题 |
| --- | --- |
| [训练与扩卡分析](docs/training/training-experiments.md) | 扩卡或调整并行策略后，训练一步需要多久？多少通信能与计算重叠？ |
| [推理与请求服务](docs/guides/usage.md#推理与请求服务) | 输入长度、批量和请求排队如何影响首个 token 的时延、生成速度和吞吐量？ |
| [反向寻优](docs/guides/skill.md#选择反向寻优方式) | 给定时延或显存目标，哪些并行布局、预取窗口和张量分片更合适？如何用事件仿真复核推荐？ |
| [容量与组网设计](docs/guides/modeling.md) | 显存够用吗？哪种超节点规模和卡间布局能满足性能目标？ |
| [瓶颈定位与校准](docs/guides/calibration.md) | 耗时主要来自计算、访存还是链路争用？如何用实测数据校准预测？ |
| [训练故障与恢复](docs/training/training-fault-recovery.md) | 掉卡或链路降速会损失多少训练进度？检查点周期和恢复策略如何影响总工期？ |

## 使用方法

在仓库根目录使用 **Python 3.11+** 安装项目。

```bash
python -m pip install -e .
```

**[网页工作台](docs/guides/web-interface.md)**　运行 `snmodel web`，打开 [http://127.0.0.1:8765](http://127.0.0.1:8765)。选择训练或推理预设，调整负载和硬件，校验后开始运行。结果页可查看时间线并下载报告。

**[命令行](docs/guides/usage.md)**　先校验配置，再运行仿真。完成后打开 `outputs/demo-training/report.md` 查看步时、显存和通信分析。

```bash
snmodel validate examples/demo_training.yaml
snmodel simulate examples/demo_training.yaml -o outputs/demo-training
```

**[Skill](skills/supernode-modeling/SKILL.md)**　可直接提出需求，例如「用 8 张卡训练，每个超节点放 4 张卡，帮我比较两种排布的步时和通信量」。

[文档目录](docs/README.md) · [Python API](docs/guides/usage.md#在-python-中运行) · [分级训练仿真](docs/training-fidelity/README.md) · [资料来源](docs/sources/README.md) · [MIT 许可](LICENSE)

## 案例展示

**同样是 8 张卡，把经常同步的卡放在一起，训练能快多少？**

[这组训练配置](examples/training_overlap_qos.yaml)包含两个超节点，每个节点 4 张卡，每步处理 256 个 token。运行下面的命令，在四个候选方案中选取数据并行域大小同为 4 的两项作对照。

```bash
snmodel size-su examples/training_overlap_qos.yaml --mode multi -o outputs/layouts
```

| 卡的排布 | 跨超节点传输的内容 | 单步耗时 | 吞吐量（token/s） |
| --- | --- | ---: | ---: |
| 同一条流水线放在同一超节点 | 数据并行梯度 | 1.706 ms | 150,096 |
| 同一数据并行组放在同一超节点 | 流水线阶段间的数据 | 0.703 ms | 364,075 |

第二种排布将流量更大的梯度同步留在超节点内，吞吐量达到第一种的 **2.43 倍**。这是合成模型和网络参数下的仿真结果。可按[案例复核方法](docs/guides/modeling.md#复核八卡排布结果)检查每种排布的跨节点流量。
