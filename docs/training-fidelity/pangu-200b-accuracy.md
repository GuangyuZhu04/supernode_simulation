# 盘古 200B-VL 逐算子精度验证

本次从已有的无时长结构图重新排程。历史实验 8 和 9 各有 rank 0 的一次训练更新。实验 8 的融合专家配置为 SL3，实验 9 为 SL2。两组共用一份预测，不能由两次观测推断 QoS 的因果效果。[新训练日志](https://github.com/GuangyuZhu04/supernode_simulation/issues/6)没有可对齐的设备事件，保留主机时间单独对照。

## 从方向和工作量入手

线性层的三种计算有相同的数学 FLOPs。令 X 的形状为 T×I，W 为 I×O，逻辑 dW 按 I×O 存放。以下是历史第二微批 KV 上投影的例子。测量为实验 9 的单次中位值，模拟为原候选集逐波服务。

| 方向 | M×N×K | 输出 | 波数 | 实测 µs | 模拟 µs |
|---|---|---|---:|---:|---:|
| XW | 4096×28672×512 | BF16 | 112 | 290.78 | 284.11 |
| dY Wᵀ | 4096×512×28672 | BF16 | 2 | 284.62 | 297.71 |
| Xᵀ dY | 512×28672×4096 | FP32 | 14 | 294.26 | 286.61 |

对每个专家按路由行数构造 gate/up、down、输入和权重梯度。空专家跳过。dW 的行数进入 K 轴，按实际分块计补齐与部分和。配方里单个分组专家跨通信块的 `fraction` 仍是整组计算的份额，不能当成独立的小矩阵重新读完整权重。Flash 列出的矩阵轴按未掩码的每文档、每头计算，实际服务按可访问的查询和键块计量。

## 历史结构的对照

DP64、CP4、EP32、四个微批。主方案覆盖 2、5、12、33 段的四种文档打包形态，保持每卡本地行数，分段在四类代表卡上循环移位。每类卡独立占用本卡资源，按显式指定的同步组汇合。使用同一套 SU400 速率和计算时钟，权重通信按原端口条带化。专家 dW 乘法按 BF16，控制处理器按两个 1 GHz 引擎、每命令 2048 周期。这些都是可切换的情景假设。

| 指标 | 实验 9 | 原 L4 | 新 L4 | 原相对差 | 新相对差 |
|---|---:|---:|---:|---:|---:|
| 设备活动 ms | 7290.77 | 6692.65 | 7453.91 | −8.20% | +2.24% |
| 本地活动 ms | 5703.33 | 6241.66 | 6326.08 | +9.44% | +10.92% |
| 暴露通信 ms | 1587.44 | 451.00 | 1127.83 | −71.59% | −28.95% |
| 可见全交换与权重通信交集 ms | 303.79 | 27.46 | 242.45 | −90.96% | −20.19% |
| MegaMoE 前向 ms | 322.90 | 416.66 | 406.40 | +29.04% | +25.86% |
| MegaMoE 反向 ms | 1118.37 | 777.97 | 1108.86 | −30.44% | −0.85% |

实验 8 的设备活动偏差从 −6.29% 变为 +4.37%。22 类同族通信累计时延的 WAPE 从 42.92% / 42.76% 降至 26.61% / 20.24%。31 组常规 GEMM 的 WAPE 从 3.98% / 3.88% 降至 2.55% / 2.37%。每个签名以实测时延中位数为参考。按签名累计绝对时延差，再除以参考时延之和。

**仍有误差抵消。** 实验 9 上本地活动多估 622.75 ms，暴露通信少估 459.61 ms。第二微批权重梯度矩阵的 WAPE 从 3.43% 升至 4.05%，第四微批尾窗从 3.22% 升至 3.52%。路由计数与 EP 统计 AR 仍分别低估 58.08% 和 66.98%。没有逐卡到达、内核精度、AICPU 指令数和端口接线证据前，保留这些分项的不确定性。此前已经检查过这两份实测，结果仅支持同场景复核。

## 新训练配置的边界

DP32、CP8、EP32、两个微批，每卡每微批 8192 个名义位置。第 2–50 步主机步时 P50 为 5294.60 ms。原 L4 为 4822.34 ms，新 L4 为 4956.37 ms，相对差从 −8.92% 变为 −6.39%。新图用 51 段和 47 段构造两个计算量不同的代表类。另用初期 S0–S11 的负载统计测试注意力面积和专家行数变化，得到 5141.46 ms。后者保持通信模板不变，只检查计算负载传播，不能外推到后续稳态。

## 复跑

独立示例只需仓库代码和项目 Python。详见[参数、计时边界和命令](../../skills/supernode-modeling/references/training-operators.md#多流与跨卡训练预测)。精细模式为显式配置，省略新增字段保留原预测方式。

```powershell
python skills/supernode-modeling/scripts/run_training_dag.py examples/training_dag_precision.yaml --graph examples/training_dag_synthetic.yaml --schedule examples/training_dag_schedule.yaml --ports examples/training_dag_ports.yaml -o outputs/dag-precision
```

完整盘古实验另需本地结构图、前次评分表和矩阵方向工具。原始 HTML 无需上传。复跑包保留 `outputs/pangu200b-su400-ports`、`outputs/issue6-pangu`、`outputs/pangu-trace-comparison`、`outputs/pangu-accuracy-v2/gemm-study` 下所需文件。先按[建图程序](../../scripts/predict_pangu_accuracy.py)写出预测和哈希，再进行[独立评分](../../scripts/score_pangu_accuracy.py)和[守恒验证](../../scripts/verify_pangu_accuracy.py)。

```powershell
python scripts/reproduce_pangu_accuracy.py --list
python scripts/reproduce_pangu_accuracy.py
```

查看 `outputs/pangu-accuracy-v2/report.html`，按实验和机制查看结果。`comparison.csv` 含前后算子时延。`levels.csv`、`checks.json` 提供两套工作量五级验证。每个主方案的 L4 目录中包含可直接传给 skill 的 `study.json`、`graph.json.gz`、`ports.json` 和 `schedule.json`。用 `dag/L4/matrix_shapes.csv` 回查形状，`dag/L4/mgraph_path.csv` 回查路径，`dag/traces/L4.trace.json` 可导入 Perfetto。


<!-- provenance: supernode-modeling/v1/ec94c86babf75bcea4336948c2597ee5 -->
