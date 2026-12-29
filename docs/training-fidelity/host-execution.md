# 训练提交、队列回压与通信控制

[合成调度清单](../../examples/training_dag_host.yaml)给出一个计算块的主机下发示例。时钟、指令周期与队列深度均为假设。先运行原图，再打开主机模型，逐项检查预算和因果边。

```powershell
$tool = "skills/supernode-modeling/scripts/run_training_dag.py"
$study = "examples/training_dag_precision.yaml"
$graph = "examples/training_dag_synthetic.yaml"
$ports = "examples/training_dag_ports.yaml"
python $tool $study --graph $graph --ports $ports --schedule examples/training_dag_host.yaml -o outputs/host-example
```

## 从提交到完成

每个代表 rank 独立持有一条 CPU 提交流、一条 runtime 入队流、每条设备流自己的环形队列，以及可配置数量的预备和消费引擎。相同主机上的不同进程暂未共享 CPU。L0 仅校验结构，L1–L4 重解时序。

| 时点 | 因果条件 |
|---|---|
| `host_start_s` | 前一次 CPU 提交结束、显式 fence 到达、runtime 队列有可用槽位，取最晚者 |
| `host_end_s` | CPU 提交开始加本次提交和 hook 的工作周期 |
| `runtime_start_s` | 本次 CPU 提交结束、前次入队完成、目标设备流的环形槽位可写，取最晚者。此时归还 runtime 槽位 |
| `runtime_end_s` | runtime 开始加运行时入队工作周期 |
| `host_ready_s` | 无预备时就是入队完成。若有 AICPU 预备，则再等待空闲引擎并执行预备工作 |
| `ready_s` | `host_ready_s` 与张量、FIFO 和通知就绪时刻 `device_ready_s` 取较晚者 |
| `start_s` | 设备流接纳调用并归还设备槽位。若属于同步集合，早到者继续占流等待同伴 |
| `active_s` | 全组到齐或本卡接纳后，执行剩余控制命令与协议启动。实际分轮传输起点另见腿明细 |

例如，CPU 在 1 µs 完成第二项提交，runtime 在 2 µs 完成入队，而张量在 12 µs 才就绪。只要此前没有占用同一流的任务，这一项即可在 12 µs 启动。如果显式要求 CPU 等到 12 µs 再开始提交，设备还要等该次提交和入队完成。两种行为的字节和计算量都可以完全相同。

## 声明工作量

- `host.clock_hz` 与 `submit_cycles` 定义每次 CPU 提交。运行时使用 `runtime_cycles` 与可选 `runtime_clock_hz`，省略后沿用 CPU 时钟。可在 `rules` 下按互斥的 `ops` 列表覆盖这两种工作周期。不要把同步等待、主机耗时统计或主机与设备的绝对时钟差换算成周期填入。
- 每个已展开的通信桶默认单独下发。计算配方中多个子项沿用一个提交。融合 EP 内部传输跳过独立提交。若同一融合核拆出了其他纯内部节点，按实际父调用边界设置 `skip_ops`，并为内部节点保留到父调用的必要数据或信号边。跳过主机提交不会删除节点原有的依赖。
- 默认采用图中的节点顺序和每节点桶顺序。已确认主机程序次序时，可用 `host.order` 显式给出全部节点 ID 的一个排列。它只决定下发次序。设备 FIFO 仍由 `fifo_streams` 或硬依赖控制。同一设备流内需要真实提交顺序时，应让两者一致。
- `runtime_depth` 限制 CPU 可提前预留的 runtime 槽位。每条设备流有 `queue_depth` 个描述符槽位，按环序回收。槽位回压来自真实的模拟消费时刻。若深度不足导致后续生产者无法入队，程序会报告依赖成环。请检查提交顺序、实际槽位和硬依赖。
- `hooks` 的 `producer` 与 `consumer` 为节点 ID。默认等生产者最后一个桶完成后，才开始提交消费者第一个桶。可指定 `producer_bucket`、`consumer_bucket` 或 `at: start`。额外的 `cycles` 是 hook 本身的 CPU 工作量，计入 `host_submit_s` 一次。多个 fence 取最晚就绪时刻。设备侧 Event Wait 没有阻塞 CPU 的证据时，用 `signals` 表达。
- `control.rules[].prepare_commands` 默认 0，可给提前准备的命令条数，也可用 `setup` 将每调用和每批对端的命令提前，或用 `all` 提前整批命令。AICPU 预备在 runtime 入队后按先到先服务处理，CCU 在汇合后仅消费剩余的命令预算。总条数不变。预备与消费采用独立引擎池。用 `host.prepare_engines` 设预备引擎数，`control.engines` 设消费引擎数。预备默认沿用控制处理器的工作周期和时钟，可成对提供 `host.prepare_clock_hz` 和 `host.prepare_cycles_per_command`。两类引擎都是结构化代理，未复现具体固件微指令。
- 主机提交、运行时、早到等待和命令处理不占用数据端口及 HBM。若控制消息或主机传输有已知字节和路径，应独立建传输节点。预备的命令已经从后置消费扣除。独占 `solo_s` 和活动窗口使用设备接纳后的时长。

## 融合专家的 AICPU 调度与 AIV 搬运

对于已把共享专家、路由块和融合 EP 拆成 DAG 节点的训练图，可在原有 Ascend、`control` 和 `board` 配置上启用 `moe_dispatch`。以下片段使用盘古历史图的操作名，其他图应按节点的 `op` 填写。合并时保留原有的控制器、主机与板内资源配置。

```yaml
moe_dispatch:
  entry_op: 共享专家
  routed_ops: [路由专家]
board:
  ep:
    path: mte
```

同一迭代、阶段、层只允许一个融合入口。开启主机模型后，入口承担一次主机提交。路由块与融合 EP 桶自动跳过独立主机提交，不应再给它们设置 `host.rules`。入口启动时释放内部工作的启动信号，每个块仍须满足原有的数据、通知和流顺序条件。这样分发可与共享专家同时推进，也不会早于融合核的主机入队。

每个就绪的路由块和融合 EP 桶按一条 AICPU 调度描述符建模，复用本卡 `control.clock_hz`、`control.cycles_per_command` 与 `control.engines`，与外部通信的后置控制命令竞争同一组模拟引擎。这是一种控制资源共享假设，尚未确认真机 AICPU 与 CCU 的独立容量、批量预下发和队列映射。每块调度只记一次，不另加 Scalar 下发开销。主卡的块数、控制工作量和排队时间写入 `summary.moe_dispatch`，已包含在控制总量及对应活动窗口中。

融合 EP 按 MTE2/MTE3 读写、共享 L2 和 AIV 的 UB 访问同时占用资源。AIV 工作量按发送侧读字节和接收侧写字节分别除以向量口速率，取较大周期数，再除以整卡 AIV 数与时钟。传输和计算沿用原有 HBM 字节与向量操作数。若已对具体 EP 操作另设 `board.operations` 路径，也要选择 `mte`。调整 Scatter 是否单独生成中间张量属于独立的工作量假设。

## 可复核指标

在 `events.csv` 查看 `host_fence_s`、`host_backpressure_s`、`runtime_queue_s`、`device_backpressure_s`、`prepare_queue_s` 和 `control_queue_s`。CPU 先检查 fence，再统计剩余的槽位回压。runtime 先统计前一任务阻塞，再统计剩余的设备槽位等待。前后两级可彼此重叠，不能把所有等待直接相加成整步。

`host_exposed_s` 是本流其余条件都满足后，本次提交仍阻塞该流的时间。多个流可同时受阻。按本卡所有受阻窗口求并集得到 `host_blocked_union_s`，排除其他设备活动后为 `host_only_idle_s`。这部分已包含在设备时间线的 `idle_s` 中。它只说明在当前图上有待下发的就绪工作，不能直接当成取消 CPU 成本后的整步收益。检查 `runtime_slots_peak` 和 `device_slots_peak`，确认峰值不超过深度。MGraph 用单独的 CPU、runtime 与预备顶点重新求解，关键路径上的工作量只计一次。分阶段的网络等待包含在对应调用的整体服务中。

建议对照四组实验，分别保留同一份图和同一张量工作量。

1. 关闭主机路径，保留原协议和命令模型。再以工作周期为 0、充足队列、无 hook 运行，核对一致性。
2. 只打开 CPU 与 runtime 工作，先用充足槽位，再将各级容量缩小。比较入队提前量、两级峰值和实际回压。
3. 保持控制命令总数，切换 `prepare_commands`。比较同组最后到达、局部空档和集体传输起点。控制器饱和时会改变后继操作的顺序。
4. 针对一条已确认的 CPU 同步改用显式 fence，并与纯设备信号对照。采集同一调用的主机线程 ID、提交起止、runtime 关联 ID、事件和流 ID、首次发包、完成以及组成员的对齐时间。用其他步骤验证，避免将样本间隙写回模型。

主机日志的训练迭代还可能含数据准备、编译、日志、检查点和尾端同步。上述模型只覆盖已声明的提交工作与关联依赖，不能自动恢复这些边界。


<!-- provenance: supernode-modeling/v1/ec94c86babf75bcea4336948c2597ee5 -->
