# TorchTitan × DeepSeek V4.1 Flash 减层训练仿真

本例依据 TorchTitan-NPU 源码，单独计算分块 loss、FSDP 本地搬运、mHC、归一化以及 EP 和 CP 通信。用 [Issue #5](https://github.com/GuangyuZhu04/supernode_simulation/issues/5) 首轮 4 组分项标定，第二轮 9 组开启重算的步时 MAPE 为 **1.97%**，未校准 L4 为 43.49%，上一版为 1.63%。新版对通信暴露和设备 Stage 的预测更接近实测，步时和重叠误差有所上升。另有一组关闭重算，单独评分。

[中文报告](REPORT.md) · [框架代码与建模公式](FRAMEWORK.md) · [实测来源](data/SOURCES.md) · [逐项对照](results/comparison.csv) · [分组误差](results/summary.csv)

## 复跑

保留目录名 `torchtitan_v41_flash`，将整个目录放在含 `supernode_sim/` 和 `skills/` 的仓库根目录。下列命令均从仓库根执行。需要 Python 3.11+、Pydantic 2.7 至 2.x、PyYAML 6+，测试另需 pytest 8+。仓库已有可用环境时直接运行即可。无需 NPU、CANN、模型权重、训练数据或网络。

```powershell
# 校验随附的结果，不改文件
python -B torchtitan_v41_flash/run.py check -o torchtitan_v41_flash/results

# 一键重算，在案例的 outputs/ 生成独立副本
python -B torchtitan_v41_flash/run.py all
```

也可以拆开运行，先检查预测再打开第二轮实测。

```powershell
python -B torchtitan_v41_flash/run.py predict
python -B torchtitan_v41_flash/run.py score
python -B torchtitan_v41_flash/run.py check
```

- `predict` 先对 [BF16 清单](config/l4.yaml) 的三个序长运行当前仓库的 `training-fidelity`，保留未拟合的 L0–L4。随后读取 [首轮分项](data/round1.csv)，重跑仅调整 Adam 的 L4，按 [计划](config/plan.yaml) 同时生成 V1、新版及两个假设对照。该阶段可在缺少第二轮时长和计数文件时运行。
- `score` 先验证配置、代码、标定数据与预测文件摘要，再按原层号、完整序长和重算开关与 [第二轮实测](data/round2.csv) 一一匹配。缺项、重复和改动均报错。
- `check` 校验冻结文件与评分的对应关系，提示引擎或 skill 版本差异。文本摘要统一 LF 以兼容 Windows 检出。请为不同实验指定不同的 `-o` 目录，单跑 `predict` 不会清理此前的评分文件。

## 单独预测一个未实测的配置

例如在 `torchtitan_v41_flash/config/custom.yaml` 写入以下内容。原层号必须按执行顺序给出，[3] 需要前面的 [2]，[24] 需要前面的 [20]。本例限一至两层，允许 0、2、3、20、24，完整序长 4096 至 8192，步长 1024。这个范围只用于同一训练栈下的探索。

```yaml
- {layer_ids: [0, 20], seq: 5120, full_ac: true}
```

```powershell
python -B torchtitan_v41_flash/run.py predict --plan torchtitan_v41_flash/config/custom.yaml -o torchtitan_v41_flash/outputs/custom
```

查看该目录的 `predictions.csv`。自定义点没有第二轮真值，不能用内置 `score` 声称验证精度。

## 检查结果

| 文件 | 内容 |
|---|---|
| [baseline.csv](results/baseline.csv) | 未校准的 3 序长 × 2 深度 × 5 层级。L0 的 `wall_ms` 是资源下界，计算等分项留空 |
| [adam_only.csv](results/adam_only.csv) | 改变单个 `adam_effective_Bps` 字段的 6 个 L4 对照，保留代理参数量 |
| [coefficients.json](results/coefficients.json) | 根据首轮 4 条数据重算的全部系数 |
| [v1.csv](results/v1.csv) 和 [v1_coefficients.json](results/v1_coefficients.json) | 上一版基于层数净差的同环境预测与系数 |
| [predictions.csv](results/predictions.csv) | 按原始层号生成的本地预测，含位置对、参数、逻辑工作量和服务分解 |
| [structure.csv](results/structure.csv) | 第二轮 [2] 重算开关的调用计数与 HCOM 核数变化核对 |
| [sensitivity.csv](results/sensitivity.csv) | 固定首轮系数，分别修改 loss 块数和专家本地除法路径。两者均为模型敏感性分析 |
| [comparison.csv](results/comparison.csv) | L4、仅 Adam、V1 和新版（`case`）的实测、预测、带符号差值和相对误差。空白表示不适用或无法估计 |
| [summary.csv](results/summary.csv) | 分组样本数、偏差、MAE、MAPE 与最大绝对百分比误差。`new` 为 `length` 与 `composition` 的并集 |
| [freeze.json](results/freeze.json) 和 [evaluation.json](results/evaluation.json) | HEAD、包版本、引擎及 skill 本地变更、输入与预测摘要、评估集与评分摘要 |

## 直接复核引擎和测试

以下 CLI 只跑 8192 的两个未校准 L4 代理，可查看原始 `result.json` 与 `kernel_breakdown.csv`。本案例走 [训练仿真 skill](../skills/supernode-modeling/SKILL.md) 的分级分析接口，不依赖网页服务。

```powershell
python -B -m supernode_sim training-fidelity torchtitan_v41_flash/config/l4.yaml --levels L4 -o torchtitan_v41_flash/outputs/cli8192
python -B -m pytest -q torchtitan_v41_flash/tests tests/test_issue5_direct.py tests/test_training_issue5.py
```

本次在 Python 3.14.3、pytest 9.0.3 下 **40 项通过**，其中案例 28 项、仓内回归 12 项。测试覆盖真实仿真引擎、块数与形状、FSDP 字节、EP/CP 拆分、重算边界、分项守恒、假设开关、数据隔离和文件变动。随附结果由干净的 `f4f0dd0` 生成。若本地已有仿真引擎或 skill 改动，`check` 会单独提示摘要差异。用 `all` 在本地重跑后即可对照。


<!-- provenance: supernode-modeling/v1/ec94c86babf75bcea4336948c2597ee5 -->
