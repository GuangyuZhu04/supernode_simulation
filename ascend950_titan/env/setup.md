# Ascend 950 镜像、设备与依赖

[单机环境首页](README.md) · [镜像和挂载](#镜像和挂载) · [版本、来源与许可](#版本来源与许可) · [训练与校准手册](../guide.md)

## 宿主机准备

在 Linux aarch64 宿主机上进入仓库的 `ascend950_titan/` 目录。安装与固件匹配的 Ascend HDK，官方部署文档使用 25.1.RC2。先确认 `npu-smi info` 能列出计划使用的 Ascend 950，再用已有 Docker 权限的账号执行下列命令。除镜像下载使用 curl 外，其余步骤不需要联网。

```bash
npu-smi info
bash env/container.sh fetch
bash env/container.sh load
DEVICES=0,1,2,3,4,5,6,7 bash env/container.sh check --min-devices 8
DEVICES=0,1,2,3,4,5,6,7 bash env/container.sh run
```

最后一条命令进入已激活的 Bash，当前目录为 `/workspace/ascend950_titan`。退出后容器会删除，仓库内生成的权重、日志和结果保留。也可直接执行命令，例如四卡检查和只读查看权重计划。

```bash
DEVICES=0,1,2,3 bash env/container.sh check --min-devices 4
DEVICES=0,1,2,3 bash env/container.sh run python3 tools/weights.py --layers 1 --plan
```

## 镜像和挂载

| 选项 | 作用 |
| --- | --- |
| `IMAGE_ARCHIVE` | 默认保存到 `downloads/dsv4_1_flash_torchtitan_a5_cann_master_newest_1116.tar.xz`。已离线传输该归档时，指定本地文件路径并直接执行 `load`。 |
| `IMAGE_SHA256` | 可设置来自可信渠道的 64 位十六进制摘要，`fetch` 与 `load` 都会校验。没有该变量时只比对官方 URL 的已知大小 2,672,291,808 字节，并打印本地 SHA256，不能据此验证来源。 |
| `IMAGE` | 已导入镜像可直接指定标签或镜像 ID，默认 `dsv4_1_flash_train_a5:cann_master_newest_1116`。运行时禁止自动拉取。 |
| `DEVICES` | 用逗号分隔物理卡号。默认挂载全部 `/dev/davinciN`，并设置容器内 `ASCEND_RT_VISIBLE_DEVICES`。进程使用从 0 开始的可见卡序号。训练卡数须与可见卡数一致。 |
| `DATA_DIR` | 可选。宿主机上的现有绝对目录会以读写方式挂到容器 `/data`，可放置较大的权重和输出。 |

`fetch` 使用 HTTPS 和断点续传，临时文件为归档名加 `.part`。若镜像更新导致校验失败，应核实版本与来源，移走旧临时文件再下载。若已有供应方核验过的本地镜像，跳过 `fetch` 和 `load`，直接使用 `IMAGE`。

容器使用主机网络和 IPC，挂载指定 NPU 及 `davinci_manager`、`devmm_svm`、`hisi_hdc`，只读挂载驱动、DCMI 和 npu-smi，读写挂载整个当前仓库到 `/workspace`。请在可信训练主机上运行。脚本使用镜像默认用户，若它是 root，产生的宿主机文件也会属于 root。容器不启用 `--privileged`。若集群有统一设备管理、挂载和访问策略，可在管理员准备好的等价容器内手动执行以下步骤。

```bash
cd /workspace/ascend950_titan
# 如有必要，先 export ASCEND_SET_ENV_PATH=/实际路径/set_env.sh
source env/activate.sh
python3 env/check.py --min-devices 8
```

`activate.sh` 默认加载 `/usr/local/Ascend/cann/set_env.sh`，校验并解包随附源码到 `.runtime/torchtitan-npu`，注入 `PYTHONPATH`，设置上游启动脚本建议的内存分配和任务队列变量。首次解包需要该目录可写，再次激活会校验缓存。检查脚本列出版本，导入训练入口、V4.1 配方和 profiler，并在每张可见卡执行小型 BF16 矩阵乘和梯度检查。它不做 HCCL 多卡训练验证。

## 版本、来源与许可

- [CANN 训练部署说明](https://gitcode.com/cann/cann-recipes-train/blob/master/llm_pretrain/deepseek_v4_1/README.md)给出 [A5 镜像](https://cann-ai.obs.cn-north-4.myhuaweicloud.com/cann-quantization/deepseek_train/dsv4_1_flash_torchtitan_a5_cann_master_newest_1116.tar.xz)、HDK、CANN 9.3.0 以及固定源码提交。文档的完整模型配方按 16 机 128 卡部署。本仓使用单机减层实验配置，显存是否足够仍取决于实际卡型、层数、序列长度和并行度。
- [固定提交的版本配套表](https://github.com/cann-framework/torchtitan-npu/blob/c787b59ed6e3bb33f8c85a4d28cac0c659606e39/docs/user-guides/installation.md)及 [requirements.txt](https://github.com/cann-framework/torchtitan-npu/blob/c787b59ed6e3bb33f8c85a4d28cac0c659606e39/requirements.txt)使用 Python 3.12、TorchTitan 0.3.0、PyTorch 2.14.0+cpu、torch-npu 2.14.0 和 Triton Ascend 3.2.1。依赖由配套镜像提供。无需在线 pip 安装。上游插件的项目元数据版本与分支名不同，以源码提交为准。
- `torchtitan-npu-c787b59e.tgz` 来自 [TorchTitan-NPU 源码归档](https://codeload.github.com/cann-framework/torchtitan-npu/tar.gz/c787b59ed6e3bb33f8c85a4d28cac0c659606e39)，提交 `c787b59ed6e3bb33f8c85a4d28cac0c659606e39`。上游归档 SHA256 为 `95bc102f29cab16d4b40ce9651e80373cec0fe2564049a8e9fcc7a56fa9e1176`。随附包仅保留运行相关 Python 源码及许可、项目元数据与依赖列表，排除了测试、技能文件、示例、其他模型的独立目录和另行许可的 PyPTO-Pro 后端。没有改写所选源码。筛选规则见 `runtime.py`。
- 所附源码保留 [BSD 3-Clause 许可和版权声明](LICENSE.torchtitan-npu)。[上游 README 的免责声明](https://github.com/cann-framework/torchtitan-npu/blob/c787b59ed6e3bb33f8c85a4d28cac0c659606e39/README.md)另有仅供非商业目的使用的说明。建议在拟商用前向上游核实适用条款。镜像、权重、固件和驱动各自适用供应方许可。

仅校验随附包时执行 `python3 env/runtime.py --verify`。维护者如需根据上述固定归档重新生成源码包和校验文件，可执行 `python3 env/runtime.py --repack /path/to/source.tar.gz`。该命令会重写仓内随附包，日常训练无需执行。
