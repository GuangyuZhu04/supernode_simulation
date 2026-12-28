# Ascend 950 单机环境

为 [DeepSeek-V4.1-Flash 减层训练](../README.md)准备 Linux ARM 容器，启动前检查依赖和可见设备。

## 主要功能

- 下载或离线导入配套镜像，加载随附的 TorchTitan-NPU 源码。
- 选择训练卡和数据目录，检查训练入口、性能采集工具及每张卡的 BF16 矩阵乘与反向计算。

## 使用方法

在可信的 Linux aarch64 宿主机上安装匹配的驱动，用有 Docker 权限的账号进入 `ascend950_titan/`。以下命令准备镜像。已有离线归档可跳过 `fetch`，已导入镜像可跳过 `fetch` 和 `load`。

```bash
npu-smi info
bash env/container.sh fetch
bash env/container.sh load
```

容器读写挂载整个仓库，并共享宿主机网络和 IPC。镜像校验、数据挂载及已有容器的激活方式见[环境配置手册](setup.md)，依赖版本和许可见[来源说明](setup.md#版本来源与许可)。

## 案例展示

在四卡服务器上指定物理卡 0–3，先检查全部可见设备，再查看单层权重计划。

```bash
export DEVICES=0,1,2,3
bash env/container.sh check --min-devices 4
bash env/container.sh run python3 tools/weights.py --layers 1 --plan
```

检查成功时会显示 `Training imports and 4 device checks passed`。`--plan` 列出约 **9.36 GiB** 的单层下载清单，不下载权重。多卡通信还需通过[四卡训练](../guide.md#准备-linux-arm-环境)验证。
