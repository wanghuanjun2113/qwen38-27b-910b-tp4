# Qwen3.8-27B · C18 Tool Calling

**暂缓生产切换。** 工具专项、公开性能与精度在本轮检查中通过。独立 L2 的私有性能项回退。[可检索报告](REPORT.html) · [独立判定](evidence/independent/L2.md)

C18 在 C17 上增加 Chat Completions 工具调用。服务负责生成调用请求，客户端负责检查参数、执行授权操作并回传结果。已有的 OpenAI 风格模型别名仍为 `qwen3.6`。工具结构、流式拼接和多轮示例见[接口说明](docs/API.md)，测试范围与结论见[验证记录](VALIDATION.md)。

[客户端调用示例](tests/tool_chat.py) · [工具协议](docs/TOOL_CALLING.md) · [指定镜像](IMAGE) · [文件校验](SHA256SUMS) · [从 C17 升级的补丁](C17-to-C18.patch) · [安装树 ID](source-trees.tsv)

## 准备服务器

- Linux ARM64，四张可用的 Ascend 910B4，配套驱动、Docker、Bash、`npu-smi`、`ss` 和 `realpath`。宿主机入口固定使用物理卡 4–7，默认 CPU 0–127、回环地址端口 19094。
- 使用 `quay.io/ascend/vllm-ascend:v0.35.0rc1` 对应的固定摘要，镜像包含 CANN 9.3.0.P253、Python 3.12.13 和 jsonschema 4.26.0。宿主机脚本检查镜像 ID，在本地缺少时按摘要拉取。安装脚本不需要联网安装 Python 包。
- 准备 Qwen3.8-27B-W8A8 的 ModelSlim 动态 INT8 权重，KV 使用 BF16。每套切片在支持直接 I/O 的本地盘预留 40 GB。镜像、权重、运行分片和凭据另备。
- 选择 C18 专用数据目录。原生 ABI 仍为 57，整套安装可保留 C17 目录供回退。两个版本占用相同设备和端口时，在启动新服务前先正常停掉旧实例。

## 宿主机一键安装与启动

从本包根目录运行。按实际环境设置数据目录和模型父目录。

```bash
sha256sum -c SHA256SUMS
export C18_DATA=/data/q38-c18
export WEIGHTS_ROOT=/home/models
bash docker-run.sh check
bash docker-run.sh install
bash docker-run.sh start
```

首次启动按提示输入完整目录，例如 `/home/models/Qwen3.8-27B-W8A8`。非交互启动可预设 `MODEL_DIR`。切片准备后，脚本在 `$C18_DATA/state/model-dir` 保存路径。下次保持 `C18_DATA` 与 `WEIGHTS_ROOT` 一致，执行 `bash docker-run.sh start` 即可复用。更换模型时请另建空数据目录。

## 在指定镜像的容器内安装

将本包根目录只读挂载至 `/release`，空的持久化数据目录挂到 `/opt/q38-c18`，模型目录只读挂到 `/weights`，驱动只读挂到 `/usr/local/Ascend/driver`。启动服务还需映射四卡、设备管理节点、网络、CPU 亲和性及共享内存，完整参数见 [docker-run.sh](docker-run.sh)。

```bash
cd /release
sha256sum -c SHA256SUMS
bash install.sh --check
bash install.sh
MODEL_DIR=/weights bash start-service.sh
```

### 从 C17 增量升级

仅适用于 C17 原始安装树。在上面的容器额外将旧版本的 `app` 目录只读挂到 `/opt/q38-c17/app`，使用以下命令代替全量安装。提供的路径必须指向原始安装的 `app`，源码仓库、服务状态目录和手工修改过的副本均不适用。安装器在临时副本核验 Git 树、应用补丁并验证目标树，旧目录保留。C18 的权重切片和服务状态独立保存。

```bash
cd /release
bash install.sh --check --from-c17 /opt/q38-c17/app
bash install.sh --from-c17 /opt/q38-c17/app
MODEL_DIR=/weights bash start-service.sh
```

回退时先停止 C18 实例，再按 C17 原安装目录、原环境变量和原数据盘启动。回退后客户端也须恢复 C17 的接口用法。

## 验证与访问控制

在另一个终端使用回环地址测试匿名或可信单租户实例。

```bash
curl -fsS http://127.0.0.1:19094/live
curl -fsS http://127.0.0.1:19094/health
curl -fsS http://127.0.0.1:19094/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.6","messages":[{"role":"user","content":"请用工具查询北京天气。"}],"tools":[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"],"additionalProperties":false}}}],"tool_choice":{"type":"function","function":{"name":"get_weather"}},"parallel_tool_calls":false,"temperature":0,"max_tokens":256,"chat_template_kwargs":{"enable_thinking":false}}'
```

客户端只在完整接收并确认 `finish_reason="tool_calls"` 后处理工具请求。执行前校验工具名、参数和调用权限。多轮使用原 `tool_call_id` 关联结果。接口回归脚本见 [live_tools.py](tests/live_tools.py)。

| 参数 | 默认值 | 说明 |
|---|---|---|
| C18_SINGLE_TENANT | 0 | 可信独占服务可设为 1，允许同范围前缀复用 |
| C18_TENANT_KEYS | 未设 | 指向受限的 JSON 文件，映射 Bearer 密钥到租户名。与单租户模式互斥 |
| C18_MAX_INFLIGHT | 64 | 含预处理、排队、活动和响应阶段的总请求上限 |
| C18_QUEUE_TIMEOUT | 60 秒 | 等待入场或热换版的时限 |
| C18_HEALTH_TIMEOUT | 10 秒 | 单步推理无进展的就绪阈值 |
| C18_PAGES | 6849 | 页池容量，最多 32 个活动请求，单请求输入和输出合计最多 131072 个位置 |
| C18_CPUS / PORT | 0-127 / 19094 | 宿主机 CPU 亲和性及回环服务端口 |

匿名请求默认不跨请求共享前缀。多租户部署在启动前设置 `C18_TENANT_KEYS`，使用独立的高熵密钥，密钥文件不放入发布包。宿主机入口将该文件只读挂载，容器内直接启动时应提供容器内绝对路径。客户端在 Authorization 请求头携带 Bearer 凭据。生产网关仍需负责 TLS、鉴权、限流及管理端点隔离。
