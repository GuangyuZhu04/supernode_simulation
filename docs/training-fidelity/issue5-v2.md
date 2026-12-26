# Issue #5 的 Ascend v2 对照与修正顺序

[TorchTitan 框架归因与单卡验证](issue5-framework.md)进一步检查专家分片组宽为 1 时的本地读写、梯度裁剪、AdamW 和同步等待。

[原始测量](https://github.com/GuangyuZhu04/supernode_simulation/issues/5) · [v2 复跑结果](https://github.com/GuangyuZhu04/supernode_simulation/issues/5#issuecomment-7939381454) · [下一轮采集清单](https://github.com/GuangyuZhu04/supernode_simulation/issues/5#issuecomment-7939739857) · [v1 误差分解](issue5.md)

**建议保留 L1 的时间分解，优先替换 AdamW 服务时间，随后校正真实工作量和通信依赖。** v2 让步时更接近训练，但绝大部分变化可以只用 HBM 速率解释。四组训练数据仍来自同一批 8×950DT、CP=2、单卡 4096 token 的实测，不能当作第二批验证样本。

## 哪个变化起了作用

在 `7224551` 上从同一份[代理清单](../../examples/training_fidelity_issue5.yaml)分别跑四组。表中每格为单层 / 双层的 ms。四个配置的 20 个 v2 步时与评论表格最大差 0.00465 ms 以内。

| 对照实验 | L0 | L1 | L2 | L3 | L4 |
|---|---:|---:|---:|---:|---:|
| v1，无 Ascend profile | 133.67 / 180.48 | 156.11 / 216.83 | 181.28 / 265.42 | 181.72 / 266.20 | 227.40 / 312.66 |
| v1 只把有效 FP32 改为 13 TFLOP/s | 134.71 / 182.47 | 156.11 / 216.83 | 181.28 / 265.42 | 181.72 / 266.20 | 227.40 / 312.66 |
| v1 只把有效 HBM 改为 1.31072 TB/s | 133.67 / 180.48 | 179.77 / 262.07 | 259.10 / 375.26 | 208.15 / 315.65 | 253.65 / 361.79 |
| v2，启用 npusim_v100 默认值 | 134.71 / 182.47 | 179.77 / 262.07 | 259.06 / 375.17 | 208.90 / 316.89 | 253.46 / 361.53 |

[速率解析](../../supernode_sim/fidelity_ascend.py#L69-L89)使用 profile 的 OUT 限制，乘以 0.8 后得到 1.31072 TB/s。只改 HBM 就能复现 L1，L2 差不到 0.09 ms，L3/L4 最大差约 1.23 ms。单改 FP32 只改变本例的 L0 资源下界，L1–L4 的 Adam 均受带宽限制。这里比较的是各项变化的净效果，不能据此推断新流水内部没有变化。

复现时采用[仅指定 profile 的文件](../../examples/npu_sim/ascend-issue5.yaml)。另一个示例 `ascend-v100.yaml` 额外设置每波次 40 个同步周期和 12% 尾波延时，实跑 L4 为 260.22 / 374.67 ms。比较前应保存完整解析后的配置。

## L2 的总误差最小，能否选作目标模型

v2 以慢卡 wall 为基准，L1、L2、L3、L4 的平均绝对百分比误差分别为 61.14%、44.18%、54.01%、45.76%。下表分析设备时间，差值统一用实测减仿真。非 Adam 计算差按 `(Computing − 实测 Adam 核累计) − (计算服务 − 模型 Adam)` 估算，假设优化器串行收尾。暴露通信差只看未重叠的部分，不能将表中各列跨级相加。

| 原层号 | 各级 Adam 差 | L1 非 Adam 计算差 | L2 非 Adam 计算差 | L1 暴露通信差 | L4 暴露通信差 |
|---|---:|---:|---:|---:|---:|
| [0] | +126.55 | +51.38 | **−27.80** | +36.97 | −6.24 |
| [2] | +126.70 | +94.61 | +15.43 | +30.21 | −13.00 |
| [2,3] | +242.21 | +165.65 | +52.66 | +39.98 | −2.48 |
| [20,24] | +242.19 | +133.26 | +20.27 | +82.21 | +39.75 |

**[0] 是反例。** L2 还没有单独模拟完整 eager 向量序列，非 Adam 计算已经高估 27.80 ms。拿单层平均残差拟合额外向量成本，甚至会得到 −6.19 ms/层。应先核对覆盖范围，避免把累计向量时间直接叠到现有代理上。

### 两项敏感性检查

- **缓存采样。** [缓存模型](../../supernode_sim/fidelity_compute.py#L101-L160)用相邻输出块估算面板复用。默认 8 个 tile 时，综合样本命中率 55%，dense 样本 62.5%。单层 dense 的投影 HBM 读写量从 L2 的 196.20 GB 降至 L3 的 75.09 GB，服务时间从 151.11 降至 103.04 ms，解释了 L2→L3 降幅中的 48.07 ms。仅把 `sample_tiles` 设为 1、2、4、8、16，单层 L3 就分别为 261.28、222.14、209.29、208.90、208.53 ms。1 个 tile 看不到跨块复用。应按实际波次与块遍历顺序固定复用几何，再做采样收敛校验，不能用样本数拟合带宽。
- **专家分组。** [代表矩阵](../../supernode_sim/fidelity_ascend.py#L92-L101)把行数按专家和 chunk 均分。仅改变 `moe_chunks` 为 1、2、4、8，单层 L3 的 routed 服务变为 38.32、50.90、50.93、100.77 ms。真实 TorchTitan 的分组矩阵乘按每专家行数和偏移执行。需要分开描述通信分块与实际 GEMM 组装，按层、rank、阶段输入真实行数和布局。

## 推荐的修正顺序

1. **独立更新优化器。** 在 L1–L4 调度前替换原 Adam 服务，保留物理峰值和其他算子的带宽上限。按实际更新的参数数、张量大小分布、dtype、调用次数和实现拟合该路径。28 B/参数只是等效流量约定。反例是把约 316.68 GB/s 设成全局有效 HBM，此时 v2 L2 会升至 1007.68 / 1450.36 ms，远超实测。
2. **修正计算图和字节。** [计算探针](../../supernode_sim/fidelity_compute.py#L230-L259)、[片上缓冲](../../supernode_sim/fidelity_pipeline.py#L65-L70)和[输出处理](../../supernode_sim/fidelity_vector.py#L173-L178)沿用 FP8 假设。需一起调整 BF16 输入输出、FP32 累加、转换算子、AG/RS payload、状态驻留和临时缓冲。按真实 forward、重算、dgrad、wgrad 拆 LM head、分块 loss、共享专家和分组 GEMM。只给实际重放的算子增加重算，另按时间线补齐 mHC、压缩、索引、向量和搬运的未覆盖工作。已有 FP8 CA 校验约束要保留，BF16 需独立匹配路径。
3. **按通信组和实际依赖调度。** 两组双层的计算和暴露通信分别变化 −32.41 和 +42.23 ms。对齐 8 卡时钟后，按组、序号、阶段和 payload 比较最早到达、最晚到达和完成时间。结合前序 GEMM 和每专家行数检验提前到达等待。CP 也使用 AllToAll，需与 EP 分开。未核对 RS 的 dtype、count 和有效带宽分子前不回填链路效率。
4. **用新增数据验证。** 先跑 [2,3]、[20,24] 的无采集和 8 rank 采集配对，共 4 次。再补单层、重算开关和单卡 2048 token，对单卡 3072 token 冻结预测。详细字段和验收口径见 [issue 评论](https://github.com/GuangyuZhu04/supernode_simulation/issues/5#issuecomment-7939739857)。

### 上次的 2.41% 如何解释

在同一批数据上，v2 的 L1 只改变了 Adam（+23.66 / +45.24 ms）。上一版分项预测使用 `C₁ − A₁ + 拟合的 Adam`，所以更换基线后增量抵消，按层数留出的预测仍为 430.06 / 733.33 ms。**2.41% 属于同一回测，暴露通信误差仍是 22.51%。** 如使用单一总残差系数，必须重新估计。由单层、双层估出的系数从 145.45 / 144.04 降至 132.83 / 131.43 ms/十亿本卡参数，复用旧值会把这次变化重复计算。

对于同层数只能给出一个预测值的模型，四组慢卡 MAE 的最小可能值为 `(35.72 + 9.29) / 4 = 11.2525 ms`。现有分项校正已达到这个下界，且同层两次观测之间的任意预测都能取得相同 MAE。继续微调全局倍率无法解决层角色差异。

## 复跑

```powershell
python -m supernode_sim training-fidelity examples/training_fidelity_issue5.yaml --ascend-profile examples/npu_sim/ascend-issue5.yaml -o outputs/issue5/v2/baseline
python scripts/analyze_training_issue5.py --v2
```

[分析脚本](../../scripts/analyze_training_issue5.py)对照[实测与两版仿真摘录](../../examples/training_fidelity_issue5.csv)，将结果写入 `outputs/issue5/v2/`。在 `analysis.json` 中查 `sensitivity` 对照和 `operator_ms` 算子时间，在 `diagnostics.csv` 查看误差分解，在 `holdout.csv` 查看留出预测。没有使用真实 NPUSim CA capture 或逐流回放，没有修改仿真器的通用默认值。
