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
- `./install.sh --check` 在临时目录核验依赖、算子和运行库。安装过程不需要映射 NPU。常规安装先校验镜像和原生归档，并行编译后检查动态库依赖、重定位和导出接口，在服务启动时实际加载。重复安装时核对构建输入和已安装的应用、运行库、算子。指纹一致可跳过重复编译。`--check` 会重新构建并额外加载动态库，`--build-from-source` 强制从源码构建。遇到已有目录与新产物不一致时拒绝覆盖。升级请使用新目录，回退时重新指向旧目录。
- 已有完整 Git 历史的克隆会从固定提交取出经过 SHA256 校验的 ABI 57 归档，存放在 `dist/`。复用 `resize.so` 和算子。固定镜像内用 [build.sh](../scripts/build.sh) 的 `--runtime-only` 模式从当前源码编译 `core.so` 与 `plan.so`，校验 `execute_controlled`、`prefix_layout`、`transfer_prefix` 和 `restore_dram` 符号及 `llguidance` 等依赖。升级时不能只复制 Python 目录。浅克隆需要访问私有仓库。源码 ZIP 不含 Git 历史，须另备归档或源码编译。
- 离线部署请先在完整克隆里执行 `python3 scripts/artifacts.py fetch`，复制输出的文件到目标机，并预先加载匹配镜像。执行 `./install.sh --offline /path/to/qweninfer-abi57-910b4-aarch64.tar.gz`。
- 从源码构建使用 `CATLASS_ROOT=/data/catlass ./install.sh --build-from-source`。构建资源要求和单独的算子安装入口见[算子说明](../operators/README.md)。

### 离线包安装

将 `QwenInfer-910B4-api-prefix.tar.gz` 和同名 `.sha256` 文件放在一起。归档含源码和经校验的 ABI 57 算子包。目标机需预先加载 [固定镜像](../docker/IMAGE)，并准备匹配的驱动和 W8A8 权重。使用新的安装目录保留旧版本，首次启动根据提示输入权重绝对路径。

```bash
sha256sum -c QwenInfer-910B4-api-prefix.tar.gz.sha256
tar -xzf QwenInfer-910B4-api-prefix.tar.gz
cd QwenInfer
export QWENINFER_HOME="$HOME/.local/share/qweninfer-api-prefix"
./install.sh --offline ./dist
./start.sh
```

## 隔离选项

**行为变更**　`./start.sh` 未指定租户设置时，默认向容器内的推理服务传入 `--single-tenant`。升级前如果使用匿名隔离，请显式加 `--no-single-tenant` 或设置 `SINGLE_TENANT=0`。

| 用途 | 启动方式 | 前缀复用 |
|---|---|---|
| 可信单租户 | `./start.sh` 或 `./start.sh --single-tenant` | 同一信任域内允许复用，默认保留 16 个检查点 |
| 多租户 | `./start.sh --tenant-keys /secure/tenants.json` | 按密钥映射的租户隔离，跨租户不复用 |
| 匿名隔离 | `./start.sh --no-single-tenant` | 不共享，检查点数量归零 |
| 保留鉴权但禁用缓存 | `./start.sh --tenant-keys /secure/tenants.json --prefix-checkpoints 0` | 不共享，不预留检查点显存 |

`TENANT_KEYS` 环境变量也可指定密钥文件。提供密钥时，启动脚本自动取消隐式单租户模式。显式开启单租户再同时配置密钥会报错。文件是 Bearer 密钥到租户名称的 JSON 映射，需限制读取权限，保存在仓库外，更新后重启。`user` 和 `cache_salt` 用于进一步区分复用范围，不能代替鉴权。部署方需处理业务鉴权、TLS 和管理接口隔离。容器内直接执行 `python3 -m qweninfer` 的默认行为不变。

## 复现推理配置

下表列出[启动脚本](../start.sh)与[默认配置](../configs/default.env)的对应关系。启动参数优先于同名设置的环境变量。

| 启动选项 | 环境变量 | 默认值 |
|---|---|---|
| `--devices` | `DEVICES` | `4,5,6,7`，支持 `0,1,2,3` |
| `--port` | `PORT` | 19094 |
| `--api-prefix` | `API_PREFIX` | `/rest/netrsn/v1/netrsn-qwenlarge`，空串恢复[旧版路径](../README.md#接口前缀) |
| `--pages` | `PAGES` | 6849 页，每页 128 tokens |
| `--width` | `WIDTH` | 32，最大投机验证宽度。设为 1 使用逐词解码 |
| `--chunk` | `CHUNK` | 18432，预填充每步上限 |
| `--prefix-checkpoints` | `PREFIX_CHECKPOINTS` | 16，范围 0–256。每份每卡约 36.71 MiB |
| `--dram-mib` | `DRAM_MIB` | `auto`，实例可用 DRAM 的 70%，0 关闭 |
| `--ssd-mib` | `SSD_MIB` | `0`，默认关闭。`auto` 使用所选盘可用空间的 80%，也可传正整数 MiB |
| `--ssd-dir` | `SSD_DIR` | 仅在开启 SSD 后选盘。默认选可用空间最大的本地 SSD，可指定宿主机绝对路径 |
| `--eager` | `EAGER` | 0，默认启用图回放和预热。显式加此选项会关闭图回放 |
| `--enable-thinking` / `--no-enable-thinking` | `ENABLE_THINKING` | `0`，默认关闭。设为 `1` 时开启，显式请求可覆盖 |
| `--single-tenant` / `--no-single-tenant` | `SINGLE_TENANT` | `auto`，未提供租户密钥时开启单租户 |

接口前缀按命令行、环境变量、内置默认值的顺序生效。升级时同步更新客户端、负载均衡器、就绪检查和监控。可先用 `./start.sh --api-prefix ''` 保持原路径。直接运行 `python3 -m qweninfer` 时只有显式传 `--api-prefix` 才会启用统一前缀。

宿主机的思考开关按请求顶层 `enable_thinking`、其他请求控制、启动命令行、环境变量、内置默认值的顺序生效。直接使用 `python3 -m qweninfer` 时请传命令行开关。改服务默认值需重启，修改单条请求无需重启。详见[思考请求规则](reasoning.md#是否生成思考)。

[DRAM 与 SSD 缓存池](kv_pool.md)以整个 TP4 实例为单位。默认只启用 DRAM 扩展，不探测或挂载 SSD 缓存目录。旧部署已设置 `SSD_MIB` 时，环境变量仍生效。启用任一层时，每卡为换出并行额外分配一个约 36.71 MiB 的临时检查点。两层都设为 0 时仅用 HBM，`--prefix-checkpoints 0` 或匿名隔离会同时关闭三级共享。

在 20002 的 0–3 卡测试，使用以下环境设置即可复现单租户、6849 页、宽度 32 和 16 份检查点的组合。保留相同的安装目录，分片和记住的权重目录可以复用。

```bash
export QWENINFER_HOME=/data/qweninfer
export DEVICES=0,1,2,3 PORT=19090
./start.sh
```

同一台主机另开终端，待服务就绪后执行以下命令。测速示例及说明见[前缀缓存测试](../benchmarks/README.md#前缀缓存测试)。

```bash
curl -fsS http://127.0.0.1:19090/rest/netrsn/v1/netrsn-qwenlarge/metrics | grep -E 'cache_config_info|prefix_capacity|prefix_frames_bytes'
python3 benchmarks/prefix_ttft.py --port 19090
```

预期指标包括 `enable_prefix_caching="True"`、`num_gpu_blocks="6849"`、`engine:prefix_capacity 16`。卡组 0–3 绑定 CPU 128–255，4–7 绑定 CPU 0–127。其他机器可按 NUMA 拓扑设置 `QWENINFER_CPUS`。启动前检查端口、设备锁和实际占用，冲突时退出。
