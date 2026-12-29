# Issue #5 实测数据来源

| 本地数据 | GitHub 原表 | 仓内摘录 |
|---|---|---|
| [round1.csv](round1.csv) · 4 组标定 | [2026-12-22 正文](https://github.com/GuangyuZhu04/supernode_simulation/issues/5) §1 步时与设备分项、§4 算子族、§5 速率与显存 | [首轮 CSV](../../examples/training_fidelity_issue5.csv)，仅保留本例所需列，去掉历史预测 |
| [round2.csv](round2.csv) · 10 组评估 | [2026-12-23 评论](https://github.com/GuangyuZhu04/supernode_simulation/issues/5#issuecomment-7975905603) 附 P0/P1 §1、§3，AdamW 见 P0 §5.1、P1 §6，重算对照见 P1 §6.1 | [第二轮 CSV](../../examples/training_fidelity_issue5_round2.csv) 与[统计说明](../../docs/training-fidelity/issue5-round2.md) |
| [round2_counts.csv](round2_counts.csv) · [2] 开关配对 | 同一评论 P1 §6.1 的 EP、GroupedMatmul 和 HCOM 计数 | [重算对照](../../docs/training-fidelity/issue5-round2.md#4-关闭重算到底省了什么)，只在评分时读取 |

核验时仓库 HEAD 为 `82feef8af95c37b745d22ef5c0f9a46fc6e2d5b2`。已查阅正文及全部三条评论，逐列比对原表与仓内摘录，再按原层号、完整序长和重算开关核对本目录两表，14 行均一致。首轮由 `case` 还原 `layer_ids`，按正文补入 `seq=8192`、`full_ac=on`。未取得服务器原始 trace，核验止于 Issue 汇总表。

## 训练条件与评估范围

DeepSeek-V4.1-Flash 1017 减层训练，GSM8K 文本。首轮报告列出 TorchTitan-NPU `c787b59e`、PyTorch 和 torch-npu 2.14.0、CANN 9.3.0。单机 8×Ascend 950DT，同一 UB 域，每卡 96 GiB，无跨机流量。dp_shard=4、CP=2、EP=FSDP=8、TP=PP=1，每步 4 条序列，梯度累积 1，单卡 token 数为 `seq/2`。BF16 混合精度、FP32 归约、AdamW。

第二轮每组各跑一次无采集和全卡采集。按 `(layer_ids, seq, full_ac)` 与首轮配对。

- **跨轮复测 4 组**，均为 8192 开重算。P0 为 `[2,3]`、`[20,24]`，P1 为 `[0]`、`[2]`。两轮采集方式和部分 loss 轨迹有差异。
- **新配置 5 组**，均为 P1 开重算。4096 的 `[2]`、`[2,3]` 和 6144 的 `[2,3]`、`[20,24]` 只改序长。6144 的 `[0,2]` 同时改变层组合与序长。
- **关闭整层重算 1 组**，仅 P1 的 `[2]`、8192，单独与同轮开启组比较。首轮没有关闭组或短序列。

## 计时与单位

- `wall_ms` 为逐步取 8 个 rank 最大 wall，再取窗口中位数。首轮第 11–13 步仅 rank0 采集。第二轮只用无采集运行计 wall，P0 取第 11–30 步，P1 依原表剔除第 16 步。`peak_gib` 为峰值显存，第二轮取无采集组稳态 active，单位 GiB。
- 设备分项取 msprof，每步单位 ms。首轮为 rank0 第 11–13 步中位数。第二轮另取全卡采集运行第 11–15 步，P0 按 §3 各卡中位数逐列再取八卡中位数，P1 直接取 §3 汇总。单卡单步满足 `stage = compute + exposed + free`，`compute` 已含 `overlap`。逐列中位数可能不闭合，设备分项也不能直接还原无采集 wall。
- `adam_ms` 为 rank0 每步 AdamW 核累计时间，第二轮按采集窗口均摊。首轮 `head_ms`、`routed_ms`、`attention_ms`、`vector_ms` 同为核族累计，跨流可能重叠。`adam_gbs` 按每个本卡更新元素 28 B 折算为十进制 GB/s，`state_gib` 为训练状态估算。第二轮未补填这些首轮专有列，也没有逐调用路由矩阵或张量存活时间线。
- 框架修订另取首轮 §4 的 `shared_ms`、`mhc_ms`、`norm_ms`、`embedding_ms`、`other_ms`。最后一项为原表的其他核，区别于旧模型的残差。§5 的 `ag_gbs`、`rs_gbs`、`ep_gbs` 是按端点估计字节与核累计时间折算的十进制 GB/s，可能包含到达偏差，RS 分子精度未独立确认。新版只把它们用于通信项之间的相对分配。


<!-- provenance: supernode-modeling/v1/ec94c86babf75bcea4336948c2597ee5 -->
