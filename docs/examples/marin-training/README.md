# Marin 535B-A23B 训练校准

[文档目录](../../README.md) · [项目首页](../../../README.md)

## 主要功能

用 Marin 的公开训练记录，检验专家并行（EP）的路由方式变化对模型算力利用率（MFU）的影响。实验按 704 卡训练配置计算代表卡的工作量，另用 16 卡、4 层的小规模仿真分析步时和显存。

## 使用方法

可直接查看[对照结果](comparison.json)，或在仓库根目录运行[示例脚本](../../../examples/marin_training.py)。

```bash
python -m examples.marin_training --output outputs/marin/comparison.json --slice-reports outputs/marin --full-config outputs/marin/704-fixed.json
```

打开 `outputs/marin/comparison.json`，查看 `matched_4k_holdout` 中的基准值、预测值和公开读数。

## 案例展示

**去掉固定容量带来的填充，MFU 会提高多少？** 在 704 张 GB200、4K 序列长度和相同的每步 token 数下，[Marin 团队](https://marin.community/blog/2026/09/29/expert-parallelism/)将专家通信改为按实际数据量发送的 ragged All-to-All。

以切换前约 **21.5%** 的 MFU 为基准，假设每次浮点运算的平均耗时不变，按工作量变化推算的 MFU 为 **22.94%**。[公开记录](https://wandb.ai/marin-community/marin/reports/535B-A23B-18T-Token-Hero-Run-Scaling-Ladder--VmlldzoxNzc2MDM5Ng)约为 **23%**。这次对照依赖同一训练任务的基准值，跨集群预测还需要独立测量。

[计算方法与来源](method.md) · [固定容量切片图](fixed_capacity.svg) · [按实际数据量发送的切片图](ragged.svg)
