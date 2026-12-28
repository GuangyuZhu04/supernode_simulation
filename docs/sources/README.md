# Kimi K3 与 Ascend 950 资料来源

[文档目录](../README.md) · [项目首页](../../README.md)

## 主要功能

这里收录 Kimi K3 的[模型配置](kimi_k3_config.json)、[文本模型源码快照](modeling_kimi_linear.py.source.txt)、[技术报告](kimi_k3_tech_report.pdf)和[许可证](Kimi-K3-LICENSE.txt)。[来源核验记录](evidence.md)列出原始发布链接、文件校验值和 Ascend 950 公开规格，说明哪些参数仍需假设或实测。

## 使用方法

从仓库根目录导入模型配置，查看 `outputs/imported-model.json` 中的 `model` 和 `missing_fields`。这一步只读取本地 JSON，无需下载权重或执行模型源码。

```powershell
python -m supernode_sim import-hf docs/sources/kimi_k3_config.json -o outputs/imported-model.json
```

## 案例展示

**核对 Kimi K3 文本主干的参数量。** 上面的快照包含 93 层，其中 69 层使用 KDA，24 层使用 MLA。导入器按张量形状算出约 2.779 万亿个参数，其中约 1,042 亿个活跃参数。这个范围不含视觉编码器、投影器和训练用的 MTP 层。

要估算这些参数在 64 张 Ascend 950DT 上占用多少显存，参见[权重精度和 KV 布局对照](../guides/calibration.md#比较权重精度和-kv-布局)。
