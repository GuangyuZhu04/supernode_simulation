# 超节点仿真文档

[项目首页](../README.md) · [安装与首次运行](../README.md#使用方法) · [示例配置](../examples/) · [硬件参数](../profiles/)

## 选择使用方式

| 想做什么 | 从哪里开始 |
| --- | --- |
| 选一个预设，调整模型或硬件并查看图表 | [网页仿真工作台](web-interface.md) |
| 用配置文件运行实验，在程序里读取结果 | [命令行、输出文件与 Python API](usage.md) |
| 用自然语言描述需求，生成场景或网络拓扑 | [使用 supernode-modeling Skill](skill.md) |
| 先了解仿真过程，不运行引擎 | [可离线打开的交互式演示](flow-animation/README.md) |

## 按问题查找

| 问题 | 使用指南 | 深入阅读 |
| --- | --- | --- |
| 模型需要多少显存，怎样排布卡和划分超节点？ | [配置、并行与方案搜索](modeling.md) | [显存构成](../skills/supernode-modeling/references/memory-breakdown.md) · [拓扑输入](../skills/supernode-modeling/references/topology.md) · [UBL 多轨网络](ubl-rail-topology.md) |
| 训练一步花在哪里，扩卡后能快多少？ | [训练任务与扩卡实验](training-experiments.md) | [L0–L4 分级训练](training-fidelity/README.md) · [多流跨卡调度](../skills/supernode-modeling/references/training-execution.md) · [弱扩展研究](../skills/supernode-modeling/references/training-weak-study.md) |
| 推理延迟由什么决定，如何满足服务目标？ | [固定批次与请求服务](usage.md#推理与请求服务) | [推理配置](../skills/supernode-modeling/references/inference.md) · [请求排队](../skills/supernode-modeling/references/serving.md) · [按目标搜索](../skills/supernode-modeling/references/feedback.md) |
| 链路中断或掉卡后，哪种恢复策略损失较少？ | [预训练故障与恢复](training-fault-recovery.md) | [通信域重建](ascend950-hccl-recovery.md) · [容错方案调研](training-recovery-survey.md) |
| 仿真值与实测相差多少，怎样校准？ | [模型导入与运行时校准](calibration.md) | [Ascend 950 单机采集](../ascend950_titan/README.md) · [训练实测对照](training-fidelity/issue5-direct.md) · [公开基准](../skills/supernode-modeling/references/public-benchmark-validation.md) |

## 可复核的案例

- [8 卡训练排布](modeling.md#复核八卡排布结果)对照两种跨节点流量。[L4 回放](examples/l4-replay/report.md)进一步拆解端口排队和信用阻塞。
- [10T 与 20T 训练](examples/training-fidelity/report.md)比较两种集群规模的步时和利用率，可下载[算子时间线](examples/training-fidelity/operator_trace.html)。
- [Kimi K3 与 Ascend 950DT](calibration.md#kimi-k3-组件存储与-ascend-950dt-样例)比较权重精度和 KV 缓存布局。[DeepSeek V4.1 Pro FP4 案例](fp4-512-case.md)展示 512 卡分阶段推理。
- [Marin 535B-A23B](examples/marin-training/README.md)用公开训练记录核对专家并行的工作量和利用率。

## 实现与维护

- [整体架构](simulation-architecture.md) · [函数级流程图](simulation-function-flows.md) · [Skill 架构与设计](skill-architecture/01-overview.md) · [算子仿真指南（英文）](operator-simulation-guide.en.md)
- [仓库结构和回归检查](development.md) · [主 Skill](../skills/supernode-modeling/SKILL.md) · [拓扑子 Skill](../skills/supernode-modeling/subskills/supernode-topology/SKILL.md)
- [资料来源与许可](sources/README.md) · [项目许可证](../LICENSE)
