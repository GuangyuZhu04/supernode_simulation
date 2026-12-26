---
name: supernode-topology
description: Generate supernode scale-up and scale-out topologies from natural-language requirements, including SO domains and directed domain links. Produce a validated topology specification, native supernode_sim hardware configuration, and Mermaid schematic; use for topology design or topology input preparation for resource and traffic simulation.
---

# 自然语言生成超节点拓扑

把用户描述整理成 `topology-spec.yaml`，用 `build_topology.py` 编译为引擎可读的硬件配置，再根据编译结果绘制 `topology.mmd`。先看用户手里有什么。

| 用户的输入和目标 | 交付物 |
| --- | --- |
| 只描述了互联，希望设计或画拓扑 | 拓扑规范、已校验的 `hardware` 片段和 Mermaid 图。到此即可交付。 |
| 已有完整场景，希望替换拓扑并做仿真 | 额外交付用 `--base` 合并并通过 `validate` 的完整场景，交回[超节点仿真主 skill](../../SKILL.md)。 |

## 生成与交付

### 把描述写成拓扑规范

1. **确定成员。** 记录总卡数、每个 scale-up（SU）域的卡数、每台主机的卡数，再列每个 scale-out（SO）域包含哪些 SU 域。例如 8 卡、每 SU 2 卡，共 4 个 SU 域。SO 域 A 可含 SU 0、1，B 可含 SU 2、3。v1 使用等大、连续编号的 SU 和主机，遇到不均匀 SU 或任意主机映射时说明限制。
2. **确定连线。** 分别写 SU 内拓扑、每个 SO 域内拓扑和 SO 域间的有向边。每条链路写速率、延迟、效率，注明单链路或端口聚合、单向或双向。每方向 400 Gbit/s 对应 `bandwidth_Bps: 5.0e+10`。双向域间连接写两条有向边。
3. **标明依据。** 在 `sources` 与 `assumptions` 保留已知输入和用户接受的合成参数。只对影响连通关系或参数含义的缺项追问。缺少关键速率时可先交付草案并列明缺项，性能结论需等参数补齐。[完整字段、单位与约束](references/specification.md) · [可编译的两域示例](examples/two_domains.yaml)

### 编译与校验

使用仓库的 Python 环境或已安装 `supernode_sim` 的解释器。优先在用户指定路径查找仓库，其次检查 `SUPERNODE_SIM_ROOT`、当前目录及其父目录中的 `supernode_sim/` 和 `pyproject.toml`。下例从仓库根目录运行。单独复制 skill 后，脚本和随附示例用实际路径，`--base` 指向用户的完整场景。

**只生成拓扑。** 下面的 8 卡示例输出含 `hardware.explicit_links` 的 YAML 片段，由编译器校验成员、链路和连通性。查看机器可读的规格可运行同一脚本的 `--schema`。

```powershell
python skills/supernode-modeling/subskills/supernode-topology/scripts/build_topology.py skills/supernode-modeling/subskills/supernode-topology/examples/two_domains.yaml --output outputs/two-domains-topology.yaml
```

**合入仿真场景。** 这里选用卡数匹配的 8 卡基线。`--base` 保留模型、负载、设备 profile、执行策略和 SLO。若卡数与并行乘积或 rank 放置冲突，报告冲突，由用户的场景决定如何调整。

```powershell
python skills/supernode-modeling/subskills/supernode-topology/scripts/build_topology.py skills/supernode-modeling/subskills/supernode-topology/examples/two_domains.yaml --base examples/independent_parallel_groups.yaml --output outputs/two-domains-scenario.yaml
python -m supernode_sim validate outputs/two-domains-scenario.yaml
```

### 画图并交付

根据编译结果的 `hardware.explicit_links` 绘制 `topology.mmd`。按 SU/SO 域分组，标出主机映射、网关、交换节点、方向、带宽和域间 link ID。大图可折叠重复节点，注明范围与数量。双向箭头只能合并两条参数一致的反向边。[Mermaid 映射与交付口径](references/specification.md#输出合并与校验)

交付拓扑规范、原生配置、Mermaid 图和复跑命令，随附用到的假设及尚缺的参数。除非用户要求无标记，新生成的 `topology.mmd` 在末尾用 `%%` 单行注释保留本页末尾的来源标识，只复制 HTML 注释内的文本。输入和编译后的配置保持原样。

## 保持模型语义

- 核对实际路径。`topology: explicit` 配合 `routing_policy: su_so` 时，同 SU 的 NPU 通信走 SU 边，跨 SU 走 SO 边。
- 此编译器生成的 Clos/Fat-tree 是共享容量的两层抽象，默认从多 spine 中确定性选一条最短路径。它适合分析流量和带宽约束，包级拥塞控制、交换机 buffer 和生产 P99 需另有依据。
- 显式图绑定卡数、域大小与成员。用 `size-su` 搜索或扫描其他候选时，只要改变 `npu_count`、`su_size` 或域成员，就逐候选重新编译并校验。

<!-- provenance: supernode-modeling/v1/96eda86dffd852ea8e4e697ed1bad932 -->
