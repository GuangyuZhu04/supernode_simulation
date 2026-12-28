# 仓库结构与回归检查

[文档目录](../README.md) · [项目首页](../../README.md) · [架构设计](../architecture/simulation-architecture.md) · [函数级流程](../architecture/simulation-function-flows.md)

## 仓库内容与本地产物

| 目录 | 用途 |
| --- | --- |
| `supernode_sim/` | 仿真引擎、命令行入口和网页工作台 |
| `ascend950_titan/` | Ascend 950 单机训练与 trace 校准工具，打包和容器脚本依赖它与 `supernode_sim/` 同级 |
| `scripts/`、`skills/` | 运行与汇总脚本、HTML 报告模板、建模 skill 和使用说明 |
| `examples/`、`profiles/` | 示例配置和硬件参数 |
| `tests/` | 自动化测试和测试数据 |
| `docs/` | [网络需求草稿](../network/supernode-network-requirements.md)、架构设计、使用指南和参考资料 |
| `outputs/` | 本地仿真结果、报告、图表、检查点和日志，Git 忽略此目录 |

演示文稿和预览放在 `outputs/presentations/`，制作工作目录放在其下的 `workspaces/`。本地下载资料和构建产物分别归档到 `outputs/downloads/` 和 `outputs/build/`。pytest 默认将缓存写入 `outputs/pytest/cache/`。

## 本地检查

在仓库根目录安装测试依赖。以下命令使用 PowerShell，前端测试使用 Node.js 24。

```powershell
python -m pip install -e ".[test]"
python scripts/check_skill.py
python -m pytest -q -ra
node --test (Get-ChildItem tests/test_*.cjs).FullName
```

`check_skill.py` 校验主技能、拓扑子技能和技能目录下 Markdown 文件中的本地路径。修改 README 时还需核对页面之间的相对路径和章节锚点。首页按主要功能、使用方法、案例展示排序，保留一个能复现的案例。新的参数、推导和补充实验放在专题文档中，从对应章节或[文档目录](../README.md)链接。

## PR 回归检查

[Supernode regression](../../.github/workflows/supernode-regression.yml) 在 PR 更新、合并队列和推送到 `main` 时运行。它会检查安装后的 `snmodel`、推理示例和 L0–L4 报告导出。合并检查 `Supernode regression gate` 汇总 Linux / Python 3.11、Windows / Python 3.14 的 pytest 结果和 Node.js 24 前端测试。任一组失败、取消或跳过都会阻止通过。

[分级训练数值基线](../../tests/fixtures/training_fidelity.csv) 来自提交 `008986e`，覆盖 10T / 20T 模型、10 万 / 20 万卡和五个级别。测试核对步时、MFU、HBM、暴露通信、链路流量和采样量。若建模公式有意变化，在 PR 中说明数值变化的依据并复核基线差异。主机耗时受运行环境影响，性能对照见[分级训练指南](../../skills/supernode-modeling/references/training-fidelity.md)。需本地归档材料的测试在材料缺失时会跳过，可在 pytest 摘要查看原因。

仓库原创代码采用 [MIT 许可证](../../LICENSE)，版权归 Guangyu Zhu 所有。第三方模型资料、论文和源码摘录的许可见[来源说明](../sources/README.md)。
