# 命令行与 Python API

[文档目录](../README.md) · [项目首页](../../README.md) · [网页工作台](web-interface.md)

按照[安装说明](../../README.md#使用方法)准备 Python 3.11+ 环境，在仓库根目录执行命令。已安装依赖时也可把 `snmodel` 替换为 `python -m supernode_sim`。Windows 用户可先用 `.\.venv\Scripts\Activate.ps1` 激活已有虚拟环境。

## 运行单个场景

```bash
snmodel validate examples/demo_training.yaml
snmodel estimate examples/demo_training.yaml -o outputs/estimate-training
snmodel simulate examples/demo_training.yaml -o outputs/demo-training
```

1. 用 `validate` 检查完整配置，包括卡数与并行组是否匹配。可从[四卡训练](../../examples/demo_training.yaml)或[四卡推理](../../examples/demo_inference.yaml)复制一份 YAML 后修改。
2. 用 `estimate` 快速估算资源需求和执行时间下界。它忽略部分争用，不能据此确认容量和服务目标均满足。
3. 用 `simulate` 跟踪事件依赖、资源争用和内存分配，查看是否可行。先从小规模开始，大规模环形集合通信展开的事件数可能随参与卡数呈平方增长。

多方案比较见[设计搜索](modeling.md#比较候选方案)。评估十万卡级的规则布局，使用[分级训练](../training-fidelity/README.md)的独立清单。故障策略的对照命令见[恢复指南](../training/training-fault-recovery.md)。

## 推理与请求服务

固定一批输入时，使用 `simulate`。若要把排队和成批时间算进首个 token 的时延，改用 `serve`，分别传入模型和请求列表。

```bash
snmodel simulate examples/demo_inference.yaml -o outputs/demo-inference
snmodel serve examples/serving_synthetic_model.yaml --serving examples/serving_synthetic_requests.yaml -o outputs/serving-example
```

| 指标 | 固定批次 `simulate` | 请求服务 `serve` |
| --- | --- | --- |
| 首个 token 时延（TTFT） | 从批次开始执行计时 | 客户端口径从各请求到达计时，包含排队、等候成批和调度 |
| 每个后续 token 的平均时延（TPOT） | 从首个到最后一个 token 的间隔除以后续 token 数 | 按成功请求分别计算，同样排除只输出一个 token 的请求 |
| 输出吞吐 | 输出 token 总量除以整批执行时间 | 成功输出 token 数除以从首个请求到达到最后一批结束的时间 |
| 服务目标（SLO） | 用最慢请求的 TTFT 和 TPOT 验证时延目标 | 按请求核对成功与达标情况，另报样本分位数 |

`serve` 按先到先服务的顺序组成固定批次，每个实例等整批结束再接收下一批。增加隔离实例也会增加总硬件。P99 只描述输入的请求样本。详见[请求配置与指标](../../skills/supernode-modeling/references/serving.md)和[与 ServingCast 的差异](../../skills/supernode-modeling/references/msmodeling-servingcast.md)。

要复现检查点开关和一个或两个隔离实例的合成对照，可执行下列脚本。[参考仿真器映射](../../skills/supernode-modeling/references/reference-simulators.md)和[湛卢训练参考](../../skills/supernode-modeling/references/zhanlu-training.md)说明了各项指标的计算依据。

```bash
python skills/supernode-modeling/scripts/evaluate_reference_simulators.py --output outputs/reference-simulators
```

## 读取结果

先看输出目录的 `report.md`。下表适用于普通场景的 `estimate` 和 `simulate`，服务、搜索与分级训练各有独立的报告格式。

| 要核对的内容 | 文件与读法 |
| --- | --- |
| 容量、通信与服务目标 | `report.md` 给出结论与假设，`result.json` 保留参数来源、配置哈希、状态和详细指标 |
| 复现实验 | 用 `config.resolved.json` 作为输入，文件已合并校准参数 |
| 哪些资源最繁忙、何时出现内存峰值 | 查看 `resources.csv` 和 `memory.csv`，区分速率单位 `unit` 与累计工作量单位 `work_unit` |
| 请求或算子耗时 | `latency_breakdown.csv` 按关键路径拆解 TTFT 和 TPOT，`operator_breakdown.csv` 给出推理与训练的算子排名和分项。[时延归因说明](../../skills/supernode-modeling/references/latency-breakdown.md) |
| 事件次序 | `simulate` 另有 `events.csv` 和 `timeline.json`，可用 Perfetto 或 Chrome Trace 打开时间线 |
| 训练和故障恢复 | [训练实验](../training/training-experiments.md)说明步时和峰值卡显存的读法。[故障记录](../training/training-fault-recovery.md#核对恢复时延与训练损失)说明恢复事件与训练损失的统计范围 |

基础单位为字节、秒和 FLOP，TB 采用十进制。报告和网页中的时延可按毫秒展示，机器可读字段 `_s` 使用秒。`tpop_s` 与 `tpot_s` 同值。不可用的分项不能按零计入。

常用命令退出码为 `0`（执行成功）、`2`（输入或图错误）和 `3`（不可行、请求失败或未达到目标）。批量任务还应逐项检查 JSON 中的状态，例如 `size-su` 会在各搜索结果内标出 `no_feasible_candidate`。

## 在 Python 中运行

```python
from supernode_sim.config import load_config
from supernode_sim.analysis import run

config = load_config("examples/demo_inference.yaml")
result = run(config, mode="simulate")
print(result["metrics"])
```

使用 `snmodel schema -o outputs/config.schema.json` 导出场景字段和约束。请求服务的独立规范用 `snmodel serving-schema -o outputs/serving.schema.json` 导出。

## 大型实验与断点恢复

超过 50,000 条事件或张量分配的大场景，默认导出全部汇总、实际峰值构成及模型明细，并精简重复的通信临时记录。`result.json` 和报告会列出原始、导出及省略行数。要导出完整原始记录，可在 `estimate` / `simulate` 后添加 `--full-detail`；这不会改变数值计算，只改变导出明细。

以下运行器在数值仿真结束后保存压缩的 JSONL 检查点，可在报告导出中断时复用数值结果。

```powershell
python -u scripts/run_reference_experiment.py examples/kimi_k3_ascend950_training_muon_128.yaml -o outputs/kimi-k3-ascend950-training-muon-128
```

再次执行相同命令，会验证配置与数值模块指纹并跳过已完成的数值执行，继续重建图和导出报告。检查点位于输出目录的 `checkpoint/`；恢复报告仍需读取记录，但不会一次性将全部原始日志载入内存。
