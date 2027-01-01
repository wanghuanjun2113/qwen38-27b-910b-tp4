# 更新记录

## 未发布

- `./start.sh` 默认把 8 个 HTTP 接口统一到 `/rest/netrsn/v1/netrsn-qwenlarge`。`--api-prefix` 可覆盖地址前缀，空串恢复旧路径。升级时请同步修改客户端、健康探针与指标采集地址。见[迁移对照表](README.md#接口前缀)。

- 增加与 `messages` 同级的 `enable_thinking`，显式布尔值优先于模板开关和推理强度。未知请求参数记录到[轮转错误日志](docs/api.md#未知参数与日志)后忽略，每份 100 MiB，最多 3 份。已知参数校验保持有效。

- 聊天默认关闭思考。`./start.sh` 和 `python3 -m qweninfer` 新增 `--enable-thinking` 与 `--no-enable-thinking`。显式请求优先，普通聊天、工具、JSON 约束与 `/tokenize` 共用同一模板选择。旧客户端如需保留普通对话的思考行为，请见[升级说明](README.md#思考开关)。

- 新增[DRAM 和本地 SSD 前缀缓存池](docs/kv_pool.md)，默认只启用 DRAM 扩展，上限为启动时可用内存的 70%。SSD 默认关闭。需要沿用 78006217 的两级自动配置时，加 `--ssd-mib auto` 或设 `SSD_MIB=auto`。支持单独关闭、手工限额和指定宿主目录。升级请用新 `QWENINFER_HOME` 运行 `./install.sh` 重建 `core.so`。
- DRAM 恢复改为一次提交，四卡拷贝与逐段完整性校验并行。保留已校验的 DRAM 副本到容量淘汰或重置，避免在首字路径释放大块映射。新增 `engine:kv_pool_dram_copy_us_total` 便于核对实际拷贝时间。
- `./start.sh` 默认开启可信单租户和跨请求前缀缓存。多租户请配置 `--tenant-keys`，需要原匿名隔离行为请传 `--no-single-tenant`。新增[启动参数与复现步骤](docs/installation.md#复现推理配置)。
- 安装时并行构建主机运行库和前向计划。默认及离线重复安装在核验输入和产物一致后复用已安装文件。

- 新增 [JSON Schema 约束、两种采样惩罚与思考预算](docs/generation.md)，兼容逐词和投机解码。新增主机采样入口，升级需要重新运行 `./install.sh`。
- 增加[客户端保护](docs/api.md#断连与慢客户端)，限制每请求输出积压和阻塞写入时间，补齐断连、引擎异常和关闭时的资源回收。
- 聊天接口新增请求级推理解析，支持 `reasoning` 与 `reasoning_content`、隐藏思考、增量响应及多轮工具历史。未设置新选项时保留原始输出。详见[推理内容解析](docs/reasoning.md)。
- 修复包含反引号的代码示例在跨片时被识别为思考结束标记或工具调用的问题。

## 0.1.0

- 将 C18 服务、原生运行时和算子迁移至单一源码树，历史版本由 Git 保存。
- 新增根目录一键安装、启动、停止和算子安装包生成入口。应用、模型与编译产物分开管理。
- 保留 C18 的服务行为和 ABI 57。详见[验证范围](docs/performance.md)。

## 历史实现

- [C18](https://github.com/wanghuanjun2113/qwen38-27b-910b-tp4/commit/20d1f03f52d6def08e6cc2cd1a65cafb2d38d8ab) 增加流式、并行与多轮工具调用。
- [C17](https://github.com/wanghuanjun2113/qwen38-27b-910b-tp4/commit/baed235a6b2fc1423a26ad81e8e446ef05dcd351) 包含租户隔离、投机回放校验和独立算子交付工具。
