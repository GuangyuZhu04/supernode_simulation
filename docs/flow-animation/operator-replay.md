# V4.1 Pro 10T 算子回放与复现

[动画目录](README.md) · [文档目录](../README.md) · [项目首页](../../README.md)

## 查看仿真记录

在浏览器中打开本地的[算子回放页面](deepseek-v41-operator-simulation.html)。可拖动进度条、用空格暂停讲解，或按左右方向键切换章节。两分钟讲解按内容安排播放速度，读取仿真耗时请看事件表中的“阶段起点”和“持续时间”。

- 在 Prefill、Draft、Verify、Commit 之间切换，点击层号筛选事件，再选择算子查看依赖和资源需求。资源需求条与时延归因条采用各自标注的比例。
- 在 Prefill 或 Verify 阶段跳到“精确绑定与展开”，查看一个共享专家的矩阵运算如何拆成三个子算子。页面支持导出内嵌 JSON，便于对照计算过程。

## 理解两种仿真范围

**整网时延**来自 [FP4 / DFlash 案例](../inference/fp4-512-case.md)对 64 层合成模型的分阶段仿真。配置使用 512 卡，TP4、EP128、SP1，输入长度 128K。Prefill 的批量为 1，Decode 的总批量为 32，两者分别计算。每个解码块长度为 8，净接受 6 个 token 是给定的条件。将 Draft、Verify 和 Commit 的耗时相加再除以 6，得到页面上的 TPOT。

**子算子展开**在第 0 层共享专家的独立单卡计算图上运行。整网案例适配器将四个阶段交给 `engine.simulate()`，不会自动应用这份 `kernel_traces`。局部示例将三矩阵预算拆成 up、gate、down，保留原事件的完成标记和后继依赖，原 FLOPs 与 HBM 访问总量保持不变。每项另设 1 微秒启动时间和 256 KiB 工作区，SwiGLU 沿用独立的 FP32 预算。该演示未使用实测算子计时，局部结果不改变整网指标。

## 重新生成页面

以下命令从仓库根目录运行，将本地副本写入 `outputs/deepseek-v41-operator-animation/`。省略 `--output` 时，脚本会更新仓库里的 HTML 文件。

```powershell
python scripts/render_deepseek_v41_operator_animation.py --output outputs/deepseek-v41-operator-animation/replay.html
```

[生成脚本](../../scripts/render_deepseek_v41_operator_animation.py)执行四阶段仿真和两个局部计算图，检查时钟、依赖、容量释放、形状不匹配的回退和工作量守恒。它从源码语法树提取函数位置，再把记录写入 [HTML 模板](../../scripts/templates/deepseek-v41-operator-animation.html)。同一输出目录中的 `animation-data.json` 保存数值和来源，`simulation/` 保存仿真报告。

本页只说明这一份独立 HTML 的生成方式。目录里的另外四个页面来自 `outputs/flow-animation/` 保存的历史 HTML 片段。
