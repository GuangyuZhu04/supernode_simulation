# 模型导入与运行时校准

[文档目录](../README.md) · [项目首页](../../README.md)

先核对模型结构、负载和硬件配置，再用同一执行环境的算子或通信数据校准耗时。最后用未参与拟合的数据检查误差。以下命令均从仓库根目录执行。

## 导入模型与硬件参数

`import-hf` 读取 Hugging Face 的结构配置，无需下载权重。可先用仓库里的 [Kimi K3 配置快照](../sources/kimi_k3_config.json) 试跑。

```powershell
python -m supernode_sim import-hf docs/sources/kimi_k3_config.json -o outputs/imported-model.json
```

1. 查看输出中的 `model` 和 `missing_fields`。通用导入器不会按模型名称推测总参数量、活跃参数量或专家结构。可用 `--overrides path/to/model-overrides.json` 补充已核实的模型字段。
2. 将 `model` 和 `sources` 合并到[完整场景](../../examples/demo_inference.yaml)，设置硬件、并行布局、精度和负载，再运行 `validate`。在 `sources` 中区分假设、公开资料、用户输入和实测，分别标为 `assumed`、`public`、`user`、`measured`。
3. 多个场景共用硬件参数时，在场景顶层写入 `calibration: calibration.example.yaml`。路径相对于场景文件，[校准文件](../../examples/calibration.example.yaml) 只接受 `hardware` 覆盖项和 `source`。运行 `estimate` 或 `simulate` 后，`config.resolved.json` 已包含合并值，可独立复跑。

## 展开算子并核对耗时

要解释一次计算中的启动、访存和工作区开销，可用 `hardware.kernel_traces` 将匹配的训练或推理组件拆成串行子算子。先查看实际事件，再按结构和 `workload_shape` 区分训练微批、Prefill 长度分布和 Decode 上下文。每个子算子可指定 GEMM 的 M/N/K、启动时间、HBM 访问量和临时工作区。

```powershell
python skills/supernode-modeling/scripts/build_operator_trace.py examples/features/synthetic-training.yaml --list --kernel dense --phase backward
python skills/supernode-modeling/scripts/evaluate_operator_traces.py --output outputs/operator-traces
```

第一条命令只列出反向计算的候选事件。第二条对比合成训练、推理场景展开前后的配置与结果，并在 `comparison.json` 中核对推理流式执行的一致性。详见[子算子输入与约束](../../skills/supernode-modeling/references/operator-traces.md)和 [GEMM 分块流水](../../skills/supernode-modeling/references/tile-pipeline.md)。

有同一工作量的核函数计时后，按名称填写 `hardware.kernel_profiles`。

| 需要核对的内容 | 填写与检查方法 |
| --- | --- |
| 工作量与适用范围 | 匹配 `flops` 和 `memory_bytes`，按需限定 `dtype`、`phase`、`hardware_name`、`calibration_context` 和 `metadata_match`。未声明的形状和软件版本不会自动验证。 |
| 计时边界 | `duration_s` 填不含启动的独占服务时间，不能低于计算和访存等物理下界。可选的 `startup_s` 会替换原启动时间，避免两处重复计入。 |
| 匹配结果 | 查看 `model_metadata.kernel_calibration` 中的命中数、覆盖率及 Prefill、Decode 分项。命中后仍计算共享 HBM 争用和计算流依赖，未命中时沿用解析模型。 |

### 使用 Ascend 算子仿真数据

原生事件可导入 CANN NPUSim 的单次 kernel `summary.json`。按二进制、tiling、形状、布局和运行环境匹配子算子，用周期和频率换算服务时间。该时间已含内部流水重叠。只有 CA 时序报告可用于计时，PV 用于功能验证。报告分别标记实测、仿真、合成和来源未指定的计时记录。

以下[合成导入示例](../../skills/supernode-modeling/references/npu-simulator.md)无需安装 CANN。查看 `kernel.report.json` 核对来源，在 `comparison.json` 中比较导入前后的结果。

```powershell
python skills/supernode-modeling/scripts/evaluate_npu_sim.py --output outputs/npu-sim
```

多机分级训练通过 `--ascend-profile` 绑定芯片参数。先运行 [v100 参考配置](../../examples/npu_sim/ascend-v100.yaml)，再用[合成 CA 记录](../../examples/npu_sim/ascend-ca.synthetic.yaml)做对照。

```powershell
python -m supernode_sim training-fidelity examples/training_fidelity.yaml --ascend-profile examples/npu_sim/ascend-v100.yaml -o outputs/ascend-fidelity/model
python -m supernode_sim training-fidelity examples/training_fidelity.yaml --ascend-profile examples/npu_sim/ascend-ca.synthetic.yaml -o outputs/ascend-fidelity/ca
```

对照两份 `report.md` 和 `ascend_pipelines.csv`。L0 检查整卡计算与 HBM 约束，L1–L4 可采用相同实现的 FP8 GEMM 时序。各级流水模型和真实 CA 报告的绑定方式见 [Ascend 多机训练](../../skills/supernode-modeling/references/training-fidelity.md#ascend-多机训练)。

## 校准通信与网络

**先核对物理路径。** 用 `hardware.io_groups` 指定各卡共享的网卡和 PCIe 资源。多网卡主机可通过 `hardware.scale_out.host_injection_Bps` 限制每个方向的总带宽，单卡注入、共享上联和显式链路仍分别限速。[硬件拓扑指南](../../skills/supernode-modeling/references/hardware-topology-fitting.md)还说明了 ECMP 多路径和 A3 分层互联的配置。

```powershell
python skills/supernode-modeling/scripts/evaluate_hardware_topology.py --output outputs/hardware-topology-fit
```

**按环境拟合通信曲线。** 用 `hardware.calibration_context` 记录芯片型号、CANN/HCCL、驱动、运行时、传输方式及计时边界。将 [HCCL 等后端采集的数据](../../skills/supernode-modeling/references/ascend-measurement-sources.md)按环境拆分，在每组内分开拟合和验证样本。下面的双环境合成示例会生成 `report.md` 和独立的 `environment.*.json` 校准包。

```powershell
python skills/supernode-modeling/scripts/build_runtime_calibration.py skills/supernode-modeling/assets/runtime-calibration.synthetic.json --output outputs/ascend-runtime-adaptation
```

`hardware.collective_models` 仅在相同环境、拓扑、通信组和传输模式下，对已采样的消息量区间做插值。变更接线、参与卡或通信模式后，应重新核对匹配情况。超出覆盖范围时回退到解析模型。详见[多环境响应曲线](../../skills/supernode-modeling/references/ascend-runtime-adaptation.md)。

**用留出样本检查误差。** MoE 的 dispatch 和 combine 可分别设置通信精度及元数据字节。单次集合通信的计时约束与原传输并行生效，保留物理路径上的资源争用。以下实验用 DeepEP 在 H800 上公开的 EP16、EP32 数据拟合，以 EP64、EP128 检验。

```powershell
python skills/supernode-modeling/scripts/fit_deepep_collectives.py --output outputs/deepep-fit
```

在 `report.md` 中逐项对照原始预测、拟合结果和公开值。[实验记录](../../skills/supernode-modeling/references/runtime-fitting.md)中四个留出点的平均绝对相对误差从 23.19% 降至 3.96%，其中 EP128 的 combine 仍偏快 10.16%。这些误差仅适用于该通信实验。

## 对照推理实测

比较前先核对模型版本、硬件与软件环境、负载分布和计时起止点。例如，固定批次仿真的首 token 时延从执行开始计时，客户端计时还可能包含排队和传输。[公开基准对照](../../skills/supernode-modeling/references/public-benchmark-validation.md)收录 DeepInfer、NVIDIA 和 Ascend 的参考数据，条件缺失时标为 `not_comparable`。公开资料中的作者估算标为 `evidence_kind: estimate`。

有逐 token 时间戳时，可用下列命令统计首 token 时延、每请求平均输出间隔、逐 token 间隔分布、端到端时延、吞吐和满足联合目标的有效吞吐。工具会单列预热、失败和未完成请求。随仓输入为合成数据，换成实测记录前请核对[时间戳格式和指标定义](../../skills/supernode-modeling/references/runtime-calibration.md)。

```powershell
python skills/supernode-modeling/scripts/analyze_inference_trace.py skills/supernode-modeling/assets/inference-trace.example.json -o outputs/trace-metrics.example.json
```

分析 Decode 的 KV 开销时，分开考虑前缀复用、设备页驻留和硬件缓存命中。静态的 `kv_offload_fraction` 仅描述卸载比例，驻留 HBM 的 KV 仍有读取开销。固定批次模型未模拟自动前缀复用、动态 KV 淘汰和重算，不能用单一命中率直接缩放 TTFT 或 TPOT。

## Kimi K3 组件存储与 Ascend 950DT 样例

这组[资料驱动的案例](../../skills/supernode-modeling/references/ascend950-kimi-k3.md)从 [Kimi K3 官方配置](../sources/README.md)的张量形状推导文本主干参数，排除视觉编码器、投影器和训练 MTP。[950DT 参考配置](../../profiles/hardware/ascend950dt_64.yaml)采用每芯片 144 GB、4 TB/s 的公开规格，64 卡对应 Atlas 950 单柜。主机内存、互联方向、传输带宽和算子效率等假设见各场景的 `sources`。运行时预测仍需[同负载实测验证](../../skills/supernode-modeling/references/kimi-k3-runtime-evidence.md)。

### 比较权重精度和 KV 布局

FP8 与 FP16 用同一结构比较权重精度。MXFP4 示例按发布格式估算路由专家的混合存储，计算采用 BF16 假设。先用 `estimate` 对比容量，再按需运行完整的 93 层事件仿真。

```powershell
python -m supernode_sim validate examples/kimi_k3_ascend950_fp8.yaml
python -m supernode_sim estimate examples/kimi_k3_ascend950_fp8.yaml -o outputs/kimi-k3-ascend950-fp8-estimate
python -m supernode_sim estimate examples/kimi_k3_ascend950_fp16.yaml -o outputs/kimi-k3-ascend950-fp16
python -m supernode_sim estimate examples/kimi_k3_ascend950_mxfp4.yaml -o outputs/kimi-k3-ascend950-mxfp4
python -m supernode_sim simulate examples/kimi_k3_ascend950_fp8.yaml -o outputs/kimi-k3-ascend950-fp8
```

五个场景的 MLA 缓存均采用 `compressed` 假设，每层每个 token 保存 512 + 64 个元素。Hugging Face 参考实现保存展开后的 K/V。下列[扫描配置](../../examples/sweep_kimi_k3_kv_layout.yaml)只改变缓存布局，可对比容量与访存需求。两种实现的实际耗时还需分别校准。

```powershell
python -m supernode_sim sweep examples/kimi_k3_ascend950_fp8.yaml --axes examples/sweep_kimi_k3_kv_layout.yaml --mode estimate -o outputs/kimi-k3-kv-layout
```

### 检查训练显存是否足够

64 卡训练即使将优化器状态卸载到 CPU，权重和梯度也可能超过可用 HBM。若结果为 `infeasible`，保留该结果，与采用 FSDP2 的 128 卡配置对比。后者将设备划为两个 64 卡的 Scale-up 域，仅用于评估分片和跨域通信的影响。

```powershell
python -m supernode_sim estimate examples/kimi_k3_ascend950_training_muon.yaml -o outputs/kimi-k3-ascend950-muon
python -m supernode_sim estimate examples/kimi_k3_ascend950_training_muon_128.yaml -o outputs/kimi-k3-ascend950-muon-128
```

先在 `memory_peaks.csv` 找到容量压力最大的内存池，再用 `component_memory.csv` 的 `bytes_at_pool_peak` 查看同一时刻权重、梯度、优化器状态和工作区的构成。各组件的独立峰值可能发生在不同时间，不能直接相加。用 `model_parameters.csv` 核对各层和组件的参数形状。纯参数预算模型会将无法归属的参数保留为 `Unassigned`。详见[组件与内存分解](../../skills/supernode-modeling/references/memory-breakdown.md)。
