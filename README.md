# QwenInfer

面向 **Qwen3.8-27B W8A8 和昇腾 910B4 TP4** 的推理框架。采用动态 INT8 权重和 BF16 KV，提供 OpenAI 风格的 Chat Completions 与文本补全接口。支持投机解码、HBM / DRAM / SSD 三级前缀缓存、Top-K / Top-P / Temperature、采样惩罚、JSON Schema 约束、思考预算、图文输入和工具调用。

[特性列表](#特性列表) · [性能对比](#与-vllm-ascend-的性能对比) · [环境与依赖](#环境与依赖) · [安装与配置](docs/installation.md) · [KV 缓存池](docs/kv_pool.md) · [架构](docs/architecture.md) · [接口前缀](#接口前缀) · [API](docs/api.md) · [思考开关](#思考开关) · [生成控制](docs/generation.md) · [推理解析](docs/reasoning.md) · [工具调用](docs/tool_calling.md) · [算子](operators/README.md) · [测试与性能](docs/performance.md) · [更新记录](CHANGELOG.md)

## 快速开始

**升级提示**　`./start.sh` 现在将全部 8 个接口挂在 `/rest/netrsn/v1/netrsn-qwenlarge` 下。客户端、健康探针和监控需一起切换。迁移期间可用 `./start.sh --api-prefix ''` 恢复旧路径。[查看路径对照](#接口前缀)。

**聊天默认关闭思考。** 单次请求可在 `messages` 同级传 `"enable_thinking":true` 开启，也可以用 `./start.sh --enable-thinking` 改变服务默认值。详见[思考开关](#思考开关)。

**`./start.sh` 默认开启可信单租户模式和跨请求前缀缓存。** 仅在所有调用方属于同一信任域时使用该默认值。多租户请传 `--tenant-keys /secure/tenants.json`。不需要共享可用 `--no-single-tenant`，详见[隔离选项](docs/installation.md#隔离选项)。

确认[环境与依赖](#环境与依赖)后，使用完整 Git 克隆。默认安装复用已校验的 ABI 57 算子和图像库，在固定镜像中编译当前源码的 `core.so` 与 `plan.so`。升级时请使用新的 `QWENINFER_HOME` 重新安装，保证启动脚本和容器里的 Python 入口配套。

```bash
git clone https://github.com/wanghuanjun2113/qwen38-27b-910b-tp4.git
cd qwen38-27b-910b-tp4
./install.sh
./start.sh
```

首次启动输入权重目录的绝对路径，例如 `/home/models/Qwen3.8-27B-W8A8`。成功切片后自动记住，下次执行 `./start.sh` 即可复用。默认物理卡 4–7、端口 19094，使用 6849 个 KV 页、16 个前缀检查点、最大投机验证宽度 32 和图预热。单请求输入和输出合计最多 131072 个 token，最多 32 个活动槽。实际并发总长度受页池容量限制。

**[KV 缓存池](docs/kv_pool.md)默认启用 DRAM，关闭 SSD。** 开启前缀共享时，整个 TP4 实例按需使用启动时可用 DRAM 的 70% 以内。共享机器可用 `./start.sh --dram-mib 8192` 限制为 8 GiB。传 `--ssd-mib auto` 可额外使用可用空间最多的本地 SSD 的 80%。仅保留 HBM 缓存请传 `--dram-mib 0 --ssd-mib 0`。无需额外软件或缓存服务。

在另一个终端检查服务并发出首个请求。API 别名沿用 `qwen3.6`。

```bash
curl -fsS http://127.0.0.1:19094/rest/netrsn/v1/netrsn-qwenlarge/health
curl -fsS http://127.0.0.1:19094/rest/netrsn/v1/netrsn-qwenlarge/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.6","messages":[{"role":"user","content":"你好"}],"max_tokens":128}'
```

服务只监听回环地址。在独立测试机可运行 `python3 benchmarks/prefix_ttft.py` 核对 2K 和 8K 两次请求的首字时延和命中量。[复现步骤](docs/installation.md#复现推理配置)包含 0–3 卡示例。停止当前实例请在仓库根目录使用相同的 `QWENINFER_HOME` 执行 `./stop.sh`。

## 接口前缀

`./start.sh` 默认等价于 `./start.sh --api-prefix /rest/netrsn/v1/netrsn-qwenlarge`。前缀替换原来的 `/v1`，也会加到分词、健康、指标和缓存重置接口上。每个实例只注册一套路由。切换前缀需要重启，模型名仍为 `qwen3.6`。

| 方法 | 旧路径 | 新的默认路径 |
|---|---|---|
| POST | `/v1/chat/completions` | `/rest/netrsn/v1/netrsn-qwenlarge/chat/completions` |
| POST | `/v1/completions` | `/rest/netrsn/v1/netrsn-qwenlarge/completions` |
| GET | `/v1/models` | `/rest/netrsn/v1/netrsn-qwenlarge/models` |
| POST | `/tokenize` | `/rest/netrsn/v1/netrsn-qwenlarge/tokenize` |
| GET | `/health` | `/rest/netrsn/v1/netrsn-qwenlarge/health` |
| GET | `/live` | `/rest/netrsn/v1/netrsn-qwenlarge/live` |
| GET | `/metrics` | `/rest/netrsn/v1/netrsn-qwenlarge/metrics` |
| POST | `/reset_prefix_cache` | `/rest/netrsn/v1/netrsn-qwenlarge/reset_prefix_cache` |

按部署需要选择一种启动方式。

```bash
./start.sh                                 # 默认使用 NetRSN 路径
./start.sh --api-prefix /team/qwen/         # 例如 /team/qwen/health
./start.sh --api-prefix ''                  # 恢复上表全部旧路径
```

命令行优先于环境变量 `API_PREFIX`。非空前缀要以 `/` 开头，末尾的斜杠自动去掉。直接使用 `python3 -m qweninfer` 且省略 `--api-prefix` 时保留旧路径。使用旧路径时 OpenAI SDK 的 `base_url` 以 `/v1` 结尾，新路径直接使用完整前缀。

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:19094/rest/netrsn/v1/netrsn-qwenlarge", api_key="local")
print(client.models.list().data[0].id)
```

[SDK 示例](examples/chat.py)可通过 `OPENAI_BASE_URL` 改地址。[测速脚本](benchmarks/README.md)支持 `--api-prefix`。业务网关只需开放所需的业务路由，缓存重置和监控应限运维访问。详见[路由规则](docs/api.md#八个路由)。

## 思考开关

`./start.sh` 和 `python3 -m qweninfer` 都支持以下启动选项。普通聊天、图文对话、工具调用和 JSON 约束共用服务默认值。请求中的显式设置仅对当前调用生效，不影响并发或后续请求。

| 启动方式 | 请求未指定 | 请求 `"enable_thinking":true` | 请求 `"enable_thinking":false` |
|---|---|---|---|
| `./start.sh` | 关闭 | 开启 | 关闭 |
| `./start.sh --enable-thinking` | 开启 | 开启 | 关闭 |
| `./start.sh --no-enable-thinking` | 关闭 | 开启 | 关闭 |

默认服务上，只让一条请求思考并将思考与正文分开返回。

```bash
curl -fsS http://127.0.0.1:19094/rest/netrsn/v1/netrsn-qwenlarge/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.6","messages":[{"role":"user","content":"计算 17+25，只回复数字。"}],"enable_thinking":true,"thinking_token_budget":64,"include_reasoning":true,"max_completion_tokens":128}'
```

- 顶层 `enable_thinking` 是自定义布尔参数，优先级最高。使用 OpenAI Python SDK 时可传 `extra_body={"enable_thinking": True}`。流式与非流式均支持。
- 仍支持 `chat_template_kwargs.enable_thinking` 和 `reasoning_effort`。省略顶层开关时，`"reasoning_effort":"none"` 关闭思考，`"reasoning_effort":"low"` 等正向强度开启思考，原有冲突检查继续生效。详见[请求优先顺序](docs/reasoning.md#是否生成思考)。
- 只设置 `thinking_token_budget`、`enable_reasoning_parser` 或 `include_reasoning` 不会开启思考。已有思考时，`include_reasoning=false` 只隐藏输出，仍会消耗生成预算。
- 分词接口和聊天使用相同模板，文本补全不受影响。宿主机可设置 `ENABLE_THINKING=1`，命令行开关优先于环境变量。升级后如要保持旧版普通对话的默认思考，请用 `--enable-thinking`，并按需对工具或 JSON 请求显式关闭。

## 未知参数与日志

对于其余部分合法的请求，服务会忽略未知字段并继续推理。在 `$QWENINFER_HOME/logs/unsupported-params.log` 记录 ERROR 级别的时间、接口路径和字段名，省略参数值、消息正文和认证头。单个文件上限 **100 MiB**，最多保留 **3 个文件**，包括当前文件、`.1` 和 `.2`。日志写入失败不阻断请求。

已支持字段的类型、取值或组合非法时仍返回 HTTP 400。例如 `"enable_thinking":"false"` 不是合法布尔值。详见[日志规则](docs/api.md#未知参数与日志)。

## 特性列表

下表列出 QwenInfer 在 **910B4 单机四卡、Qwen3.8-27B W8A8** 配置下对 vLLM 常用特性的支持情况。

![支持][yes] 支持（见右栏限制）　![暂不支持][no] 暂不支持

| 类别 | 关键特性 | QwenInfer | 支持范围与限制 |
|---|---|:---:|---|
| [引擎](docs/architecture.md) | 连续批处理 | ![支持][yes] | 生成过程中可接纳新请求，最多 32 个活动槽 |
| | 分块预填充 | ![支持][yes] | 长提示分块处理，预填充与解码交替调度 |
| | 分页 KV 缓存 | ![支持][yes] | 每页 128 个 token，单请求上限 128K，并发总长受页池限制 |
| | 自动前缀缓存（APC） | ![支持][yes] | `start.sh` 默认单租户共享，指定密钥时按租户隔离，可显式关闭 |
| | 投机解码 | ![支持][yes] | MTP 与历史片段匹配，支持贪心和随机采样 |
| | EAGLE、DFlash 投机解码 | ![暂不支持][no] | 草稿来源限定为模型自带的 MTP 和历史片段 |
| | 解码图捕获与回放 | ![支持][yes] | 使用昇腾 ACL 图，`--eager` 可关闭图回放 |
| | 前缀 KV 缓存卸载 | ![支持][yes] | [DRAM 和本地 SSD](docs/kv_pool.md) 保留已提交的前缀 KV 与线性注意力检查点，按需恢复 |
| | 活动请求换出、跨实例共享 | ![暂不支持][no] | 活动解码仍依赖 HBM，缓存仅在本服务进程内复用 |
| [部署](docs/installation.md) | 张量并行（TP） | ![支持][yes] | 固定单机 TP4，四张 910B4 协同推理 |
| | 数据与流水线并行 | ![暂不支持][no] | 未内置数据并行（DP）或流水线并行（PP） |
| | 预填充与解码分离 | ![暂不支持][no] | 两阶段在同一组设备上执行 |
| | W8A8 量化推理 | ![支持][yes] | INT8 权重、动态 INT8 激活，KV 缓存使用 BF16 |
| | FP8 KV 缓存 | ![暂不支持][no] | 当前配置没有 FP8 或 MXFP8 缓存选项 |
| | LoRA 适配器 | ![暂不支持][no] | 不支持按请求加载或切换适配器 |
| [生成](docs/generation.md) | 贪心与随机采样 | ![支持][yes] | `temperature`、`top_k`、`top_p`、`seed` |
| | 出现惩罚与频率惩罚 | ![支持][yes] | `presence_penalty`、`frequency_penalty`，取值均为 −2 到 2 |
| | 重复惩罚与词元偏置 | ![暂不支持][no] | `repetition_penalty`、`logit_bias` 记录并忽略 |
| | 总输出上限 | ![支持][yes] | `max_completion_tokens` 优先于 `max_tokens`，思考和正文共用预算 |
| | 停止字符串 | ![支持][yes] | `stop` 接受字符串或列表，不与 JSON 正文约束组合 |
| | 指定停止 token ID | ![暂不支持][no] | `stop_token_ids` 记录并忽略 |
| | 单 token 对数概率 | ![支持][yes] | `logprobs` 仅限非流式且输出上限为 1，`top_logprobs` 可取 1–20 |
| | 多 token 与提示词概率 | ![暂不支持][no] | 不返回逐步生成分数或 `prompt_logprobs` |
| | 多候选采样与束搜索 | ![暂不支持][no] | 每个请求仅支持 `n=1` |
| | JSON Schema 约束解码 | ![支持][yes] | `response_format` 或 `structured_outputs.json`，限 llguidance 子集 |
| | 正则、选项与文法约束 | ![暂不支持][no] | 不提供独立的 `regex`、`choice` 或 `grammar` 模式 |
| [交互](docs/reasoning.md) | 思考解析与显隐 | ![支持][yes] | `include_reasoning` 控制显隐，兼容 `reasoning` 和 `reasoning_content` |
| | [服务与请求级思考开关](#思考开关) | ![支持][yes] | 默认关闭，请求优先。支持流式、非流式、逐词与投机解码 |
| | 思考预算与推理强度 | ![支持][yes] | `thinking_token_budget` 限制长度，`reasoning_effort` 调节强度 |
| | [工具调用](docs/tool_calling.md) | ![支持][yes] | 支持 `tool_choice`、并行与多轮调用，同轮不能约束 JSON 正文 |
| | [单图与多图输入](docs/api.md#直接调用) | ![支持][yes] | 支持图片数据 URI 和授权目录下的本地图片，不抓取远程图片 |
| | 音频与视频输入 | ![暂不支持][no] | 当前多模态入口仅接收静态图片 |
| [服务](docs/api.md) | 聊天与文本补全 | ![支持][yes] | Chat Completions 与 Completions 均支持 JSON、SSE 和用量统计 |
| | 批量提示词请求 | ![暂不支持][no] | 文本补全每次接收一条文本或一维 token ID 列表 |
| | Responses API | ![暂不支持][no] | 未提供 `/v1/responses` |
| | 向量嵌入与重排 | ![暂不支持][no] | 未提供 `/v1/embeddings` 或 `/rerank` |
| | 断连取消与慢客户端保护 | ![支持][yes] | 取消断开的请求，限制输出积压与写入等待时间 |
| | 统一接口前缀 | ![支持][yes] | [全部 8 个接口](#接口前缀)，支持自定义及旧路径模式 |
| | 健康检查与运行指标 | ![支持][yes] | 当前前缀下的 `/health`、`/live`、`/metrics` |

特性选取参考 vLLM 的[功能矩阵](https://docs.vllm.ai/en/latest/features/#compatibility-matrix)、[在线服务](https://docs.vllm.ai/en/latest/serving/online_serving/)、[投机解码](https://docs.vllm.ai/en/latest/features/speculative_decoding/)和[结构化输出](https://docs.vllm.ai/en/latest/features/structured_outputs/)。[调度器](qweninfer/engine/scheduler.py)、[请求校验](qweninfer/api/protocol.py)和[服务路由](qweninfer/api/server.py)可用于核对本项目的支持范围。

[yes]: docs/assets/supported.svg
[no]: docs/assets/unsupported.svg

## 与 vLLM-Ascend 的性能对比

以下是引入 DRAM 和 SSD 前的历史数据。复现该存储配置需加 `--dram-mib 0 --ssd-mib 0`。比较时还须保持思考模板一致，旧版普通聊天省略开关时可用新版 `--enable-thinking` 对齐。启用主机缓存时，运行内存会随前缀换出而增长，表中内存峰值不适用于已填充的缓存池。

在同一台配备 4 张 Ascend 910B4 的服务器上，QwenInfer 的单卡输出吞吐为 vLLM-Ascend 基线的 **2.22–3.18 倍**。按平均时延降低至少 60% 的目标，首词时延（TTFT）有 6/7 档达标，后续每个输出 token 的平均时延（TPOT）有 2/7 档达标。两项同时达标的两档均为 2048 个输入 token，并发分别为 4 和 16。

### 七档 AISBench 实测

表中按 **vLLM-Ascend 历史单轮 → QwenInfer 三轮均值** 排列。时延单位为 ms，单卡输出吞吐为四卡总输出 token/s 除以 4。降幅和倍数按未舍入的均值计算。

| 输入 token | 并发 | TTFT | 降幅 | TPOT | 降幅 | 单卡输出 token/s | 倍数 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2048 | 4 | 1987.72 → **225.42** | 88.66% | 10.977 → **3.794** | 65.44% | 76.06 → **241.85** | 3.18× |
| 2048 | 8 | 1235.11 → **311.00** | 74.82% | 13.630 → **5.548** | 59.30% | 129.53 → **293.56** | 2.27× |
| 2048 | 16 | 2304.91 → **482.55** | 79.06% | 21.054 → **7.841** | 62.76% | 166.77 → **450.76** | 2.70× |
| 16384 | 4 | 3460.99 → **1219.67** | 64.76% | 15.407 → **6.850** | 55.54% | 52.52 → **119.75** | 2.28× |
| 16384 | 8 | 6871.35 → **1704.75** | 75.19% | 24.518 → **10.651** | 56.56% | 63.07 → **156.90** | 2.49× |
| 65536 | 2 | 11812.15 → **4936.92** | 58.20% | 17.937 → **7.843** | 56.27% | 16.86 → **38.12** | 2.26× |
| 65536 | 4 | 16336.13 → **6064.33** | 62.88% | 34.942 → **16.440** | 52.95% | 19.46 → **43.23** | 2.22× |

### 启动时间与主机内存

| 指标 | vLLM-Ascend | QwenInfer | 降幅 |
|---|---:|---:|---:|
| 启动至首个有效输出（秒） | 417.581 | **27.260** | 93.47% |
| 启动至首个有效输出的主机内存峰值（GB） | 22.583 | **5.408** | 76.05% |
| 启动至第七档测试结束的主机内存峰值（GB） | 23.152 | **6.364** | 72.51% |

启动计时从执行 `docker run` 前开始。QwenInfer 使用已准备好的权重分片和算子，首次离线切片和编译另计。内存取服务容器的主机 cgroup 高水位（1 GB = 10⁹ 字节），不含 NPU 显存。表中 QwenInfer 的内存值为三轮峰值的平均值。单轮最高值在第七档结束前为 **6.366 GB**，计入测试结束后到服务退出前的采样则为 **6.369 GB**。

<details>
<summary>测试配置与可比性</summary>

- **版本**　QwenInfer [453ee87](https://github.com/wanghuanjun2113/qwen38-27b-910b-tp4/commit/453ee87875f4b2b5b889d8e86775af6836f1c462) 于 2026-12-30 以三个独立进程各跑一轮，共 552 条请求。vLLM-Ascend `0.35.0rc1` 采用 2026-12-26 封存的 `base09` 单轮结果，共 184 条请求。两端均使用下方[固定镜像](docker/IMAGE)、Qwen3.8-27B W8A8 动态 INT8 权重、BF16 KV 和 TP4。
- **推理配置**　QwenInfer 使用可信单租户、6849 页、16 个前缀检查点、最大验证宽度 32 和 90 个预热图。vLLM-Ascend 启用前缀缓存、异步调度和 MTP，草稿长度为 3。两端最大活动请求数均为 32。
- **负载**　表中输入为标称长度，模板后平均约为 2100、16436、65588 个 token。每档请求数为并发的 4 倍，每条固定输出 1024 个 token，温度为 0，`request_rate=0`，首批请求计入均值。
- **解读**　输入消息和实际 token 用量已对齐，两端生成文本存在差异。本表仅比较性能。基线为历史单轮，首批时延会影响均值，尤其是 2048 输入、并发 4 的场景。

</details>

## 生成控制

`presence_penalty` 和 `frequency_penalty` 的取值为 −2 至 2，默认关闭。通过 `response_format` 或 `structured_outputs.json` 传入 JSON Schema，服务在每步选词前限制可用 token。聊天请求还可分别指定总上限 `max_completion_tokens`、思考上限 `thinking_token_budget` 和强度 `reasoning_effort`。

[参数、组合限制与 curl 示例](docs/generation.md) · [OpenAI SDK 与 Pydantic 示例](examples/controls.py) · [断连和慢客户端保护](docs/api.md#断连与慢客户端)

## 推理内容与正文分离

生成思考时，聊天请求顶层设置 `enable_reasoning_parser=true` 可从 `reasoning` 或 `reasoning_content` 读取相同的思考内容，`content` 只返回正文。设置 `include_reasoning=false` 隐藏思考。支持流式增量、投机解码和多轮工具调用。是否实际生成思考见[思考开关](#思考开关)。

[请求参数与示例](docs/reasoning.md) · [Python 客户端](examples/reasoning.py)

## 环境与依赖

**固定运行环境为 Linux ARM64、4 张 Ascend 910B4、CANN `9.3.0.P253` 和 QwenInfer 原生 ABI `57`。** `./install.sh` 使用镜像内的 CANN 与 Python 依赖。宿主机按下表准备驱动、Docker、命令行工具和模型文件即可。

### 宿主机

下表记录 20002 上通过验证的组合，便于新服务器复现。驱动、固件、操作系统和 Docker 的实测版本不代表最低支持版本。

| 项目 | 20002 实测或部署要求 |
|---|---|
| 硬件 | `aarch64`，4 张 `Ascend910B4` 做 TP4。[原生执行器](csrc/runtime/core.cpp)要求容器内恰好可见 4 张该型号的卡 |
| 驱动与固件 | Ascend Driver `26.1.1`，设备 Firmware `9.0.0.9.220`。启动时从宿主机挂载驱动、DCMI 和设备节点 |
| 操作系统与容器 | openEuler `24.03 LTS-SP3`，Docker Engine `18.09.0`，当前用户需有 Docker 操作权限 |
| 命令行工具 | Python `3.10+`（实测 `3.11.6`）、Git `2.43.0`、Bash `5.2.15`，以及 `npu-smi`、`ss`、`flock`、`realpath`、`sha256sum`、`diff` |
| 权重与存储 | `Qwen3.8-27B-W8A8`，ModelSlim 动态 INT8、BF16 KV。首次切片每套另预留约 40 GB 支持 `O_DIRECT` 的本地盘空间。[切片脚本](scripts/prepare_weights.sh)会核对配置、权重索引、分词器和聊天模板 |

### Docker 镜像与原生库

镜像标签为 `quay.io/ascend/vllm-ascend:v0.35.0rc1`。[docker/IMAGE](docker/IMAGE) 按以下摘要拉取，[启动脚本](docker/common.sh)还会核对平台和镜像 ID。请使用该摘要，避免同名标签更新后引入差异。

```text
quay.io/ascend/vllm-ascend@sha256:5e043eb84ab423dfaec5deb437bd3fa9d254a7278c2f466250f36fab60a3358f
```

| 组件 | 镜像内版本 | 用途 |
|---|---|---|
| 基础系统 | Ubuntu `22.04.5 LTS`，glibc `2.35`，Python `3.12.13` | ARM64 服务、切片和构建环境 |
| CANN Toolkit、Ascend-cann-910b-ops | **`9.3.0.P253`**，内部版本 `V100R001C13SPC001B200` | [算子安装器](operators/build/installer.py)校验 `/usr/local/Ascend/cann` 指向 `/usr/local/Ascend/cann-9.3.0.P253` |
| CANN Runtime、HCCL | 版本头文件均为 `9.3.0` | 设备执行与卡间通信。核对补丁号请查看下方安装信息 |
| FLA NPU | `flash-linear-attention-npu-a2==26.11.0.dev20261210+f7a61ae` | 线性注意力依赖的 `libcust_opapi.so` 与自定义 OPP |
| PyTorch | `torch==2.13.0+cpu` | 权重切片和图像缩放使用的 ATen CPU 库 |
| 镜像内其他框架包 | `vllm-ascend==0.35.0rc1`、`vllm==0.35.0+empty`、`torch-npu==2.13.0.post1+dev20261216` | 记录镜像组成。QwenInfer 自行调度推理，启动入口为 `python3 -m qweninfer`，无需启动 vLLM 服务 |

### Python、客户端与源码编译

[requirements.txt](requirements.txt) 和 [pyproject.toml](pyproject.toml) 声明 Python 依赖范围。以下为固定镜像中的实测版本。默认安装使用固定镜像内的 G++ 编译主机运行库，无需单独准备 CATLASS。

| 使用场景 | 实测版本或要求 |
|---|---|
| HTTP、模板与分词 | `aiohttp 3.14.5`、`Jinja2 3.1.6`、`tokenizers 0.23.3` |
| 数值与图像 | `numpy 2.3.5`、`Pillow 13.0.0` |
| JSON 约束和校验 | `llguidance 1.7.6`、`jsonschema 4.26.0`、`referencing 0.37.0` |
| 权重核验 | `safetensors 0.8.0`，用于 [check_derived.py](qweninfer/weights/check_derived.py) |
| 示例客户端 | OpenAI Python SDK `3.72.0`，项目可选依赖为 `openai>=2`。直接用 curl 调用无需 SDK |
| [原生框架编译](scripts/build.sh) | G++ `11.4.0`，运行时使用 C++17，图像缩放模块使用 C++20 |
| [算子源码编译](operators/README.md) | Bisheng（Clang `15.0.5`）、`triton 3.6.0`、`triton-ascend 3.6.0+dev20261215`。额外设置 `CATLASS_ROOT` 指向 CATLASS 提交 `4de8fe570a` 对应的源码目录，[编译脚本](operators/build/kernels.sh)校验头文件树摘要 |

<details>
<summary>在新服务器上核对驱动、固件、CANN 补丁号及 Python 包</summary>

从仓库根目录执行。将 `4` 替换为实际物理卡号。`./install.sh --check` 会准备固定镜像并在临时目录重新构建和加载动态库、检查算子，不启动推理服务。预检容器不映射 NPU，在 20002 上会出现 `Failed to obtain the console log level` 提示。请同时检查预检的退出码和最终结果。

```bash
npu-smi info -t board -i 4 | grep -E 'Software Version|Firmware Version'
./install.sh --check
docker run --rm -i --network none --entrypoint /bin/bash "$(cat docker/IMAGE)" <<'CHECK'
set -eu
cd /usr/local/Ascend/cann/aarch64-linux
grep -hE '^(package_name|version|innerversion)=' ascend_{toolkit,ops}_install.info
python3 -V
python3 - <<'PY'
from importlib.metadata import version
for name in ("vllm-ascend", "vllm", "torch", "torch-npu", "flash-linear-attention-npu-a2",
             "triton", "triton-ascend", "aiohttp", "Jinja2", "tokenizers", "numpy", "Pillow",
             "llguidance", "jsonschema", "referencing", "safetensors", "openai"):
    print(f"{name}=={version(name)}")
PY
CHECK
```

</details>

## 一键生成算子安装包

```bash
./build_ops.sh
bash dist/qweninfer-ops-910b4-aarch64.run --check
bash dist/qweninfer-ops-910b4-aarch64.run --list
```

默认复用固定版本的预编译算子。要从当前源码重新编译后打包，准备 CATLASS 头文件并运行 `CATLASS_ROOT=/data/catlass ./build_ops.sh --from-source`。输出为单文件安装包和 SHA256 校验文件。全量安装已包含算子，无需再次安装。

## 工程导航

| 目录 | 用途 |
|---|---|
| [qweninfer/](qweninfer/) | Python 服务、调度、模型适配、前缀缓存、权重处理与工具解析 |
| [csrc/](csrc/) | C++ 常驻执行器、模型前向计划、采样和图像缩放 |
| [operators/](operators/) | Triton、Ascend C、CATLASS 源码及一键编译与打包 |
| [configs/](configs/) · [docker/](docker/) · [scripts/](scripts/) | 默认参数、固定镜像、安装和运行管理 |
| [examples/](examples/) | 聊天、流式输出、采样、结构化输出、图片与工具调用 |
| [tests/](tests/) · [benchmarks/](benchmarks/) | 单元、集成、精度、算子验证和服务测速 |
| [docs/](docs/) | 使用、架构、开发与验证说明 |

## 验证状态

工程基于 C18，保留 ABI 57。历史 C18 的独立 L2 私有性能项未通过。本文的[七档公开性能复测](#与-vllm-ascend-的性能对比)记录历史工程化版本。新增生成控制的正确性与资源回收检查见[测试入口](tests/README.md)。代码来源和第三方声明见 [NOTICE](NOTICE.md) 与[算子许可](operators/LICENSES/)。
