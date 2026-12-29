# 使用 supernode-modeling Skill

[文档目录](../README.md) · [项目首页](../../README.md) · [Skill 入口](../../skills/supernode-modeling/SKILL.md)

Skill 负责收集模型、负载、并行策略与拓扑，调用 `supernode_sim` 执行仿真，再根据配置来源、报告和时间线解释结果。你可以直接引用仓库中的 [SKILL.md](../../skills/supernode-modeling/SKILL.md)，也可将整个 [supernode-modeling 目录](../../skills/supernode-modeling/)复制到个人技能目录，保留 `scripts/`、`references/`、`assets/` 与 `subskills/`。运行环境应能访问本项目或已安装的 Python 包。使用随仓示例需要仓库文件。

## 安装或更新反向寻优

使用同一份代码中的 Skill 和仿真引擎。在 Python 3.11 或更高版本的项目虚拟环境里，从仓库根目录运行以下命令。

```bash
python -m pip install -e .
python scripts/check_skill.py
snmodel feedback --help
snmodel smart-sharding --help
```

确认 `feedback` 帮助里有 `--top-k`、`--screening` 和 `--audit`，`smart-sharding` 帮助里有 `--joint-search` 和 `--designs`。可编辑安装会跟随当前检出目录的源码更新。若使用普通安装，拉取更新后执行 `python -m pip install --upgrade .`。若曾把 Skill 复制到其他目录，也要从同一版本同步整个 `skills/supernode-modeling/`，保留自己的定制内容，重新加载 Skill 后再试。

在其他目录使用时，用 `SUPERNODE_SIM_ROOT` 指定仓库根目录。下面的示例路径均相对仓库根目录，使用自有配置时也可传绝对路径。找不到新选项时，用 `python -m supernode_sim feedback --help` 核对当前解释器实际加载的版本，检查 `snmodel` 是否指向旧环境。

## 提交建模需求

例如，想复现首页的八卡训练对照，可以直接提出以下要求。

> 使用 $supernode-modeling 分析 examples/training_overlap_qos.yaml。总卡数和每步处理的 token 数保持不变，比较两种排布的训练步时和跨节点流量。请给出复跑命令和报告路径。

实际建模时，Skill 默认启动或复用[网页工作台](web-interface.md)，打开可编辑的输入页。启动器不会自行提交仿真。如需只用命令行，在任务里注明即可。手动启动方式如下。

```powershell
python skills/supernode-modeling/scripts/launch_frontend.py --project-root .
```

启动器会显示实际页面地址、输出目录与日志位置，端口被占用时会尝试其他端口。默认任务目录为 `outputs/skill-web/<端口>/`。环境检查与服务复用规则见[前端启动说明](../../skills/supernode-modeling/references/frontend.md)。

## 选择反向寻优方式

默认用 [`feedback`](../../skills/supernode-modeling/references/feedback.md) 从推理时延目标反推布局和负载。已有训练场景时可直接[对比完整训练步](../../skills/supernode-modeling/references/training-feedback.md)。需要为每个激活和权重选分片时，指定 [`smart-sharding`](../../skills/supernode-modeling/references/smart-sharding.md)。

| 你可以这样提问 | Skill 会做什么 |
| --- | --- |
| “使用 $supernode-modeling，按给定 TTFT 和 TPOT 反推吞吐最高的推理配置。” | 用 `feedback` 沿用分组约束，联合检查 Prefill、Decode 和峰值内存 |
| “固定八卡和请求，允许注意力与专家自由组合分片，和当前配置对比。” | 在相同负载上对照默认搜索和 `feedback --layout-search independent`，重新推导两组内层副本数 |
| “锁定全局 batch，比较 FSDP、预取层数和梯度重叠，按步时选方案。” | `feedback --top-k 4` 初筛后，使用原生训练事件图复核。可改按 MFU 或带故障日历的有效 MFU 排序 |
| “分别为十万和二十万卡找合适的 EP、FSDP 和排布。” | `training-fidelity --search` 在每个模型和卡数组内初筛，再用 MGraph 复核 |
| “用 SMART-Sharding 对训练残差块逐张量分片，检查预取窗口够不够。” | `smart-sharding --top-k 4 --joint-search` 让前反向共同参与搜索，用代表卡事件调度核对动态峰值和时间 |

以下命令分别使用独立的输出目录。推理未指定 `--top-k` 时仍执行完整网格。

```powershell
python -m supernode_sim feedback examples/demo_inference.yaml --search examples/feedback_inference.yaml -o outputs/demo-feedback
python -m supernode_sim feedback examples/independent_parallel_groups.yaml --search examples/feedback_independent.yaml -o outputs/feedback-independent
python -m supernode_sim feedback examples/training_overlap_qos.yaml --search examples/feedback_training.yaml --audit -o outputs/train-search
python -m supernode_sim training-fidelity examples/training_fidelity.yaml --search examples/feedback_fidelity.yaml --levels L2 --mgraph -o outputs/fleet-search
python -m supernode_sim smart-sharding examples/smart_sharding_prefetch.yaml -o outputs/smart-sharding-prefetch
python -m supernode_sim smart-sharding examples/smart_sharding.yaml --designs examples/smart_sharding_designs.yaml --top-k 4 -o outputs/sharding-designs
```

两阶段模式保留解析前 K 项，再补入基线与多样化候选。实际复核数可能大于 K。推荐依据是事件仿真结果。原生与分级搜索可加 `--audit` 额外复核剩余合法候选，检查初筛错过了多少性能。逐张量搜索的最优性只适用于声明的解析模型和允许布局。

## 仿真 MegaMoE 算子

可直接提出「使用 $supernode-modeling，按实际专家行数和两个方向的发送载荷比较 MegaMoE 的前向与反向，分别报告计算、EP 重叠和核外 Scatter」。单次融合调用与整步训练图共用 DAG 引擎。无需私有 trace 即可跑通公开示例。

```powershell
python skills/supernode-modeling/scripts/run_training_dag.py examples/training_dag_precision.yaml --megamoe examples/training_megamoe.yaml -o outputs/moe
```

打开 `outputs/moe/L4/megamoe.csv` 核对时延并集和实际面板配对。输入清单、参考配置、盘古 CP4 预设与复跑方法见 [MegaMoE 性能仿真](../../skills/supernode-modeling/references/megamoe.md)。

## 生成网络拓扑

只做组网时，可以直接使用 [supernode-topology](../../skills/supernode-modeling/subskills/supernode-topology/SKILL.md)。它先整理独立的拓扑规范，再编译为硬件片段或完整场景。

> 4 个超节点，每个 2 张卡，前两个在 SO 域 A，后两个在域 B。SU 用全互联，SO 用 Clos，两域之间每方向 400 Gbit/s。

[双域示例](../../skills/supernode-modeling/subskills/supernode-topology/examples/two_domains.yaml)区分了 4 个 SU 域和 2 个 SO 域，并注明了带宽、时延和效率的假设。以下命令在仓库根目录运行。

```bash
python skills/supernode-modeling/subskills/supernode-topology/scripts/build_topology.py --schema -o outputs/topology.schema.json
python skills/supernode-modeling/subskills/supernode-topology/scripts/build_topology.py skills/supernode-modeling/subskills/supernode-topology/examples/two_domains.yaml -o outputs/topology.hardware.yaml
```

`topology.hardware.yaml` 只包含硬件、来源和假设。用 `--base` 合入[八卡推理配置](../../examples/independent_parallel_groups.yaml)，生成可以校验和执行的场景。

```bash
python skills/supernode-modeling/subskills/supernode-topology/scripts/build_topology.py skills/supernode-modeling/subskills/supernode-topology/examples/two_domains.yaml --base examples/independent_parallel_groups.yaml -o outputs/scenario.topology.yaml
snmodel validate outputs/scenario.topology.yaml
snmodel simulate outputs/scenario.topology.yaml -o outputs/topology-simulation
```

编译器将域成员展开为有向链路，使用 `routing_policy: su_so`。同一超节点内走 SU 链路，跨超节点走 SO 链路。改变卡数或域划分后需要重新编译，并确保并行组与卡数匹配。字段和子技能独立安装方式见[拓扑输入说明](../../skills/supernode-modeling/references/topology.md)与[子技能入口](../../skills/supernode-modeling/subskills/supernode-topology/SKILL.md)。

## 检查 Skill 来源

主技能、拓扑子技能和各自的 Markdown 参考文档带有独立的来源注释。正常渲染时注释不可见，读取文件源码的 AI 和本地脚本可以识别。拿到待查原文件或目录后，从仓库根目录运行下方命令，将路径换成待查材料的位置。

```powershell
python skills/supernode-modeling/scripts/skill_watermark.py check "path/to/candidate"
```

- `watermarks` 给出已知标记所在文件、行号及对应的原文路径。`report` 代表技能交付物的通用标记。
- `text_matches` 列出需要人工比对的原文和待查行号。脚本忽略大小写、空白和标点，要求同一篇文档中至少有两个不同且不重叠的 24 字符片段，每段至少含 8 个汉字。重复一个片段不累计。
- `scanned` 记录已检查的文件数。退出码 0 表示有线索，1 表示未命中，2 表示出错。目录扫描递归读取常见的 UTF-8 文档、图形源码、Python 和 YAML 文件，检查 `errors` 了解未读成功的文件。

技能自带的运行时校准、DeepEP 拟合、硬件拓扑评估、参考仿真器对照和训练任务评估脚本会自动标记新生成的 `report.md`。单独运行仿真引擎不添加技能标记。

通过技能交付其他新报告时可运行 `python skills/supernode-modeling/scripts/skill_watermark.py stamp outputs/demo-inference/report.md`。此命令只给明确列出的 Markdown、HTML、SVG 或 Mermaid 文件追加注释，重复运行不会重复添加。保留原始配置、数值结果和已有签名文件。

检测只在本地进行，无联网回传或使用者标识。公开标记可以被复制或删除，文本重合也可能来自正常引用。请结合原文件和版本记录复核。只读过资料、完全改写或只提供截图时，可能没有可检测的线索。
