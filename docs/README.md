# 超节点仿真文档

[项目首页](../README.md) · [安装与首次运行](../README.md#使用方法) · [示例配置](../examples/) · [硬件参数](../profiles/)

## 主要功能

按问题选择专题。除非文中另有说明，示例命令均从仓库根目录运行。

| 主题 | 从这里开始 | 深入阅读 |
| --- | --- | --- |
| 反向寻优 | [选择搜索方式](guides/skill.md#选择反向寻优方式) · [训练策略和 MGraph 复核](../skills/supernode-modeling/references/training-feedback.md) | [逐张量分片和多硬件设计点](../skills/supernode-modeling/references/smart-sharding.md) · [推理时延约束](../skills/supernode-modeling/references/feedback.md) |
| 训练性能与扩卡 | [训练任务与扩卡实验](training/training-experiments.md) · [L0–L4 分级仿真](training-fidelity/README.md) | [多流跨卡调度](../skills/supernode-modeling/references/training-execution.md) · [弱扩展研究](../skills/supernode-modeling/references/training-weak-study.md) · [970DT 四场景分析](training/ascend970dt-training-four-scenarios-handoff-20261127.md)（需本地归档） |
| 推理与服务 | [固定批次](../skills/supernode-modeling/references/inference.md) · [请求排队](../skills/supernode-modeling/references/serving.md) · [FP4 512 卡案例](inference/fp4-512-case.md) | [按时延目标搜索](../skills/supernode-modeling/references/feedback.md) · [FP4 算子实验](inference/v41-fp4-operator-matrix.md) · [SP/CP 细粒度仿真](inference/cp-fine-operator-study.md)与[预算计算](inference/cp-fine-budget-recipes.md) |
| 显存与组网 | [配置与方案搜索](guides/modeling.md) · [显存构成](../skills/supernode-modeling/references/memory-breakdown.md) | [拓扑输入](../skills/supernode-modeling/references/topology.md) · [UBL 多轨网络](network/ubl-rail-topology.md) · [L4 通信回放](examples/l4-replay/report.md) · [网络需求草稿](network/supernode-network-requirements.md) |
| 训练故障恢复 | [故障注入与恢复策略](training/training-fault-recovery.md) | [Ascend 950 通信域重建](training/ascend950-hccl-recovery.md) · [容错方案调研](training/training-recovery-survey.md) |
| 校准与验证 | [模型导入与运行时校准](guides/calibration.md) · [Ascend 950 单机采集](../ascend950_titan/README.md) | [实测对照](training-fidelity/issue5-direct.md) · [Marin 训练校准](examples/marin-training/README.md) · [公开基准](../skills/supernode-modeling/references/public-benchmark-validation.md) |

## 使用方法

- **交互运行**　按[网页工作台指南](guides/web-interface.md)选择预设、调整参数并下载报告。只想了解执行过程，可打开[离线动画](flow-animation/README.md)。
- **命令行与 Python API**　先[校验配置并运行仿真](guides/usage.md)，再根据任务选择[八卡训练排布](guides/modeling.md#复核八卡排布结果)、[推理与服务对照](guides/usage.md#推理与请求服务)或 [Kimi K3 显存估算](guides/calibration.md#kimi-k3-组件存储与-ascend-950dt-样例)。
- **自然语言建模**　按[使用指南](guides/skill.md)向 [supernode-modeling](../skills/supernode-modeling/SKILL.md) 描述模型、负载和集群，生成可复跑的配置。只设计互联时可直接使用[拓扑子技能](../skills/supernode-modeling/subskills/supernode-topology/SKILL.md)。

了解实现可从[整体架构](architecture/simulation-architecture.md)进入[函数流程图](architecture/simulation-function-flows.md)、[算子仿真指南（英文）](architecture/operator-simulation-guide.en.md)或 [Skill 设计](skill-architecture/01-overview.md)。修改代码前可查阅[仓库结构与回归检查](guides/development.md)、[资料来源](sources/README.md)和[项目许可](../LICENSE)。

## 案例展示

**训练卡数翻倍，为什么单步耗时几乎不变？** 在[分级训练示例](../examples/training_fidelity.yaml)中，每张卡每步处理 2,048 个 token。下面的命令只运行 L4，便于比较不同规模。

```bash
snmodel training-fidelity examples/training_fidelity.yaml --levels L4 -o outputs/levels-l4
```

在 `outputs/levels-l4/report.md` 中选取标称 10T 模型的两行，也可直接查看[随仓报告](examples/training-fidelity/report.md)和[算子时间线](examples/training-fidelity/operator_trace.html)。

| 训练卡数 | 每步总量（token） | 单步耗时 | 吞吐量（token/s） |
| ---: | ---: | ---: | ---: |
| 100,000 | 204,800,000 | 21.120 秒 | 9,696,912 |
| 200,000 | 409,600,000 | 21.123 秒 | 19,390,745 |

这组仿真固定了每张卡的工作量。卡数翻倍后，每步处理的 token 数也翻倍，所以步时接近、总吞吐量接近两倍。模型和硬件参数均为合成假设。
