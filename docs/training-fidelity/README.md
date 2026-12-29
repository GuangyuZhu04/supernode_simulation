# L0–L4 分级训练仿真

[文档目录](../README.md) · [训练仿真实验](../training/training-experiments.md) · [项目首页](../../README.md)

## 主要功能

`training-fidelity` 用同一份模型和硬件配置，估算不同集群规模下的混合专家模型（MoE）训练步时、每卡显存需求和模型算力利用率（MFU）。

- [L0](l0.md) 检查显存容量，估算计算和通信完全重叠时的步时下界。
- [L1](l1.md) 调度算子和集合通信，区分与计算重叠的通信和拖长步时的通信。
- [L2](l2.md) 至 [L4](l4.md) 用局部仿真逐步细化计算分块、网络分包、[缓存与拥塞](l3.md)、微操作和信用流控对步时的影响。

## 使用方法

按[项目安装说明](../../README.md#使用方法)准备环境，在仓库根目录运行[示例清单](../../examples/training_fidelity.yaml)。默认用代表卡估算负载均衡的集群，省略 `--levels` 会运行全部五级。

```powershell
python -m supernode_sim training-fidelity examples/training_fidelity.yaml -o outputs/levels
```

在 `outputs/levels/report.md` 比较各级结果，打开 `operator_trace.html` 查看计算和通信重叠的时间段。要定位某张卡引起的等待，可改用[逐层跨卡调度](../training/training-experiments.md#定位跨卡等待)。

## 案例展示

**10T 模型在 10 万卡上训练，一步有多少时间用于通信？** 这组示例采用合成的模型形状、硬件速率和网络参数，结果未经真机校准。

| 指标 | L0 | L1 | L2 | L3 | L4 |
|---|---:|---:|---:|---:|---:|
| 步时（秒） | 14.16 | 16.59 | 17.08 | 21.27 | 21.12 |
| MFU | 6.60% | 5.64% | 5.48% | 4.40% | 4.43% |

在 L4 的 21.12 秒中，**17.93 秒仅有通信在执行**，占整步的 84.9%。另有 2.55 秒的通信与计算重叠，剩余 0.64 秒仅执行计算。

[完整示例报告](../examples/training-fidelity/report.md) · [时间构成图](../examples/training-fidelity/step_activity.svg) · [五级特性对照](features.md) · [实现方案与验证方法](implementation.md)

盘古训练的实测复核见[跨卡调度与硬件验证](pangu-schedule-v3.md)和[访存、MegaMoE 与通信分项验证](pangu-compute-v4.md)。复跑完整对照需要本地归档。
