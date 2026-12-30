# 安装、启动和升级

在 Linux ARM64 宿主机准备四张 910B4、昇腾驱动、Docker、Python 3.10+、Git、Bash、flock、sha256sum、ss、npu-smi。模型使用 Qwen3.8-27B-W8A8 动态 INT8 版本。每套分片在支持直接 I/O 的本地盘预留 40 GB。镜像为 vLLM-Ascend 0.35.0rc1，使用 [固定摘要](../docker/IMAGE)，包含 Python 3.12.13 和 CANN 9.3.0.P253。

## 宿主机入口

```bash
export QWENINFER_HOME=/data/qweninfer
./install.sh
./start.sh
```

请在同一环境使用 `./stop.sh`。停止脚本只作用于带有当前数据目录标签的容器。首次启动输入模型绝对路径，或直接传 `./start.sh --model /home/models/Qwen3.8-27B-W8A8`。记住路径后，可以用 `--model` 换模型目录。启动保持在前台，另一个终端运行客户端。

- 省略 `QWENINFER_HOME` 时使用 `~/.local/share/qweninfer`。其中 `app/` 为安装的 Python 源码，`lib/` 为运行库，`ops/` 为算子，`config/model-dir` 保存权重路径，`weights/` 保存按元数据区分的分片，`cache/` 为编译和运行临时目录。
- `./install.sh --check` 在临时目录核验依赖、算子和运行库。安装过程不需要映射 NPU。重复执行会校验一致性，遇到不同内容时拒绝覆盖。升级请使用新目录，回退时重新指向旧目录。
- 已有完整 Git 历史的克隆会从固定提交取出经过 SHA256 校验的 ABI 57 归档，存放在 `dist/`。复用 `resize.so` 和算子。固定镜像内用 [build.sh](../scripts/build.sh) 的 `--runtime-only` 模式从当前源码编译 `core.so` 与 `plan.so`，校验 `execute_controlled` 符号及 `llguidance` 等依赖。升级时不能只复制 Python 目录。浅克隆需要访问私有仓库。源码 ZIP 不含 Git 历史，须另备归档或源码编译。
- 离线部署请先在完整克隆里执行 `python3 scripts/artifacts.py fetch`，复制输出的文件到目标机，并预先加载匹配镜像。执行 `./install.sh --offline /path/to/qweninfer-abi57-910b4-aarch64.tar.gz`。
- 从源码构建使用 `CATLASS_ROOT=/data/catlass ./install.sh --build-from-source`。构建资源要求和单独的算子安装入口见[算子说明](../operators/README.md)。

## 隔离选项

默认匿名流量不跨请求共享前缀。可信独占实例可运行 `./start.sh --single-tenant`。多租户请运行 `./start.sh --tenant-keys /secure/tenants.json`，文件是 Bearer 密钥到租户名称的 JSON 映射。两种选择互斥。密钥文件需限制读取权限，保存在仓库外，更新后重启。部署方需处理业务鉴权、TLS 和管理接口隔离。

[默认配置](../configs/default.env)允许环境变量覆盖。启动参数优先于环境变量。`./start.sh --devices 4,5,6,7 --port 19094 --pages 6849` 对应验证配置。该卡组对应 CPU 0–127，其他机器应按 NUMA 拓扑设置 `QWENINFER_CPUS`。启动前检查端口、设备锁和实际占用，冲突时退出。
