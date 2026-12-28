# 交互式仿真示意

[文档目录](../README.md) · [项目首页](../../README.md)

## 主要功能

离线动画展示一批请求如何穿过超节点，以及算子计算、访存和通信如何影响推理时延。

| 想了解的内容 | 可打开的动画 |
| --- | --- |
| 从场景输入到结果分析 | [仿真全流程](supernode-simulation-flow.html) · [一批请求的执行过程](supernode-case-film.html) |
| 首个和后续 token 的时延构成 | [Kimi 与 DeepSeek 时延分解](inference-timing-explained.html) · [时延计算函数](inference-timing-functions.html) |
| 模型各层的算子依赖与资源需求 | [V4.1 Pro 10T 算子回放](deepseek-v41-operator-simulation.html) |

## 使用方法

下载仓库后，用浏览器打开本地 HTML 文件。页面内嵌脚本和仿真数据，无需启动服务。GitHub 文件页只显示源码。历史动画标注的函数位置对应当时的代码版本，当前实现可查[整体架构图](../architecture/simulation-architecture.md)和[函数流程图](../architecture/simulation-function-flows.md)。

## 案例展示

**一次解码平均多久输出一个 token？** 打开 [V4.1 Pro 10T 算子回放](deepseek-v41-operator-simulation.html)，跳到“汇成 TTFT / TPOT”一章。依次查看 Draft、Verify 和 Commit 三个阶段的耗时。

在这组 512 卡合成配置下，一轮解码共耗时约 **53.28 毫秒**。按每轮净接受 6 个 token 计算，平均输出间隔（TPOT）约为 **8.88 毫秒**。这组数值来自页面内嵌的仿真记录。详见[案例假设与复现方法](operator-replay.md)。
