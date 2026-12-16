# 十万卡与二十万卡分级训练推算

对大规模、规则、均衡的 FP8 MoE 训练，使用独立清单和普通 CLI。原生逐事件 `simulate` 仍用于小规模逐卡明细。需要真实数据集分桶、故障与恢复策略时选 [training-weak-study](training-weak-study.md)。

```powershell
python -m supernode_sim training-fidelity examples/training_fidelity.yaml --levels L0 -o outputs/levels/L0
```

省略 `--levels` 可执行全部支持的级别。查看 `report.md`、`cases.csv` 和 `result.json`。在结果的 `config` 中核对所有输入，在 `cases[].expansion` 中核对实际展开量。各级共用一份逻辑工作量与容量账本。

## 适用范围

- [清单](../../../examples/training_fidelity.yaml) 保留弱扩展研究的模型假设，10T、20T 是标称量，按形状推得约 9.649T、19.844T。精确参训 100000、200000 卡，采用合成 SU1000、FSDP4000、EP32，外层 DP 为 25、50。换成其他 SU 时须同时核对卡数和 `su_rtt_us`。不自动取整。单卡 2048 token，完整序列 8192，CP4。固定每卡负载，卡数翻倍时全局 batch 也翻倍。
- 所有层的 MHA/GQA、MoE 结构相同。TP=PP=1、整层重算、BF16 激活和梯度、FP32 Adam，梯度累积为 1。所有设备均衡，路由均匀。优先检查 HBM 准入，失败时保留原因，不给步时。替换硬件假设和来源后，用独立实测检验。
- 固定候选数、硬件参数和采样预算时，每个点只计算一个代表卡和最多三个层模板。输入嵌入、末层输出及中间层按重数合并。完整 SU 与组的同域通信比例按周期和整数求和计算，不遍历卡、专家或层。对数级的几何计算与输入整数位宽有关。候选数、不同模型数和输出行数仍会影响主机成本。不能用此模式还原每个 rank 的事件、无规则拓扑或长尾。
- **L0** 取整步计算、HBM、SU 和 SO 的服务时间最大值。计算含重算和 Adam，MFU 分子只计有效前反向。忽略启动与依赖，用于筛除明显不可行的目标。输出是给定假设下的乐观估算。
