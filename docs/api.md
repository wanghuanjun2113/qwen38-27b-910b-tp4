# 接口、参数和边界

以发布版 `qweninfer/api/server.py` 的 `Service.app` 和 `Service.generate` 为准。服务器只监听 `127.0.0.1`，以下命令在宿主机执行。默认 19094 来自发布脚本，直接运行 Python 模块且省略端口时默认 19090。模型权重为 Qwen3.8-27B，API 别名沿用 `qwen3.6`。

## 八个路由

下表及本页接口名为相对路径。使用 `./start.sh` 时将其接到 `/rest/netrsn/v1/netrsn-qwenlarge` 或自定义的 `--api-prefix` 后。`/v1` 如果已在前缀中，无需再加一次。每个接口只有一个有效路径，未注册路径返回 404。可查阅[新旧完整路径](../README.md#接口前缀)。

[路径处理](../qweninfer/api/paths.py)要求非空前缀以 `/` 开始，至少包含一个路径段。段内允许英文字母、数字及 `. _ ~ -`，禁止单独的 `.`、`..`、中间空段、百分号、查询串和片段。自动去除尾部斜杠。`./start.sh --api-prefix ''` 使用旧路径，聊天、补全和模型列表以 `/v1` 开头，其余五个接口从根路径访问。直接运行 `python3 -m qweninfer` 默认使用旧路径，可显式传 `--api-prefix`。请求日志记录实际路径，不记录查询串。

| 方法 | 前缀后的路径 | 输入和结果 |
|---|---|---|
| GET | `/live` | 进程及驱动任务存活为 200，驱动不可用为 503 |
| GET | `/health` | 200 就绪，503 未就绪。含 ready、reason、busy_seconds、模型、前向库 revision、策略 policy、累计步数 steps、热更状态 updating 与 last_update |
| GET | `/models` | 单个模型的 ID 和最大总长度 131072 |
| GET | `/metrics` | 文本指标，含 KV 页数、活动比例、等待数、前缀命中、投机接受、回放、内存分配 |
| POST | `/tokenize` | 输入 messages 或 prompt，返回 tokens、count、max_model_len。模板和图像占位均计入 |
| POST | `/chat/completions` | messages，非流式读取 choices[0].message.content，流式读取 delta.content |
| POST | `/completions` | 一条 prompt 字符串或一维 token ID 数组，读取 choices[0].text。字符串按原文分词，ID 直接送入引擎 |
| POST | `/reset_prefix_cache` | 多租户模式返回 403。其他模式空闲时返回 {"ok":true}。有活动、排队、热更请求时返回 HTTP 409。清空 HBM、DRAM 和 SSD，保留累计计数。空闲时会等待在途换出 |

字段必须符合 JSON 类型，不能将字符串当作布尔值。top_k 和 top_p 各自的两种拼写只能传一种。两个生成路由均支持流式和非流式采样。使用 [采样示例](#直接调用) 复现。未提供 temperature 时使用贪心解码。

## 直接调用

以下示例用于匿名或可信单租户部署。多租户模式在分词和生成请求中增加 Authorization 头，值为 Bearer、一个空格及本租户的密钥。密钥从私密配置读取，不随包提供。缺失或错误返回 401。管理端点只应暴露给运维方。

```bash
url=http://127.0.0.1:19094/rest/netrsn/v1/netrsn-qwenlarge
curl -fsS "$url/health"
curl -fsS "$url/models"
curl -fsS "$url/metrics" | grep -E 'cache_config|cache_usage|num_requests|prefix_cache|kv_pool|replayed_positions'
curl -fsS "$url/tokenize" -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"你好"}],"chat_template_kwargs":{"enable_thinking":false}}'
curl -fsS "$url/completions" -H 'Content-Type: application/json' \
  -d '{"prompt":"The capital of France is","max_tokens":1,"logprobs":true,"top_logprobs":5}'
curl -fsSN "$url/chat/completions" -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.6","messages":[{"role":"user","content":"解释前缀缓存"}],"temperature":0,"max_tokens":128,"stream":true,"stream_options":{"include_usage":true},"chat_template_kwargs":{"enable_thinking":false}}'
```

SSE 响应以 `data: [DONE]` 结束。一次推送可能包含多个已验证 token。若请求用量，结束前另发带 usage 和空 choices 的事件。非流式响应直接带 usage，含 prompt_tokens、completion_tokens、total_tokens 和 prompt_tokens_details.cached_tokens。

**本地图片**。宿主机启动前设置 `export MEDIA_ROOT=/data/images`，把 PNG 放在该目录并将其以相同绝对路径只读挂载。容器内直接启动也要传入同名环境变量。

```bash
curl -fsS http://127.0.0.1:19094/rest/netrsn/v1/netrsn-qwenlarge/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"file:///data/images/demo.png"}},{"type":"text","text":"描述图片"}]}],"temperature":0,"max_tokens":128,"chat_template_kwargs":{"enable_thinking":false}}'
```

可在同一 content 数组放多张静态图片。也支持 `data:image/png;base64,...`，无需挂载。禁止 HTTP(S) 图片和越出媒体目录的路径。本地文件最大 32 MiB，HTTP 请求体最大 64 MiB。自动缩放、图像占位展开与三轴位置计算见 `qweninfer/models/qwen38/vision.py`。原生编码器单图最多 65536 个 patch。没有视频、音频或外站拉取功能。

**重置**只在隔离实例或明确可清空时执行，影响实例中所有缓存作用域。

```bash
curl -fsS -X POST http://127.0.0.1:19094/rest/netrsn/v1/netrsn-qwenlarge/reset_prefix_cache
```

## 请求字段

| 字段 | 服务行为 |
|---|---|
| model | 可省略。显式指定必须是 qwen3.6 |
| messages / prompt | 只传一项。消息列表按权重自带的 chat_template.jinja 渲染。文本补全不自动加聊天模板 |
| max_completion_tokens / max_tokens | 前者优先，正整数。思考、标记、正文及工具调用共用总上限。默认最多 1024 且不超过剩余上下文 |
| enable_thinking | 自定义顶层布尔值，和 messages 平级，优先于模板开关、reasoning_effort 及启动设置。只适用于聊天和含 messages 的 /tokenize |
| thinking_token_budget | 聊天思考上限，单独指定不会开启思考。0 立即闭合，-1 或省略时不限 |
| reasoning_effort | 聊天推理强度。支持 none、minimal、low、medium、high、xhigh、max，映射见[模板行为](generation.md) |
| presence_penalty / frequency_penalty | 已生成 token 的出现惩罚与按次数惩罚，均为 [−2, 2]，默认 0 |
| response_format / structured_outputs.json | 两种入口择一。支持 text、json_object 与 json_schema，详见[结构化输出](generation.md) |
| temperature | 默认 0 走贪心，正有限值启用随机采样 |
| top_k / topK | 默认 -1，-1 或 0 表示不限，1 到 248077 按分数截断，同分按 ID 升序。1 走贪心 |
| top_p / topP | 默认 1，范围 (0,1]。归一化后保留累计概率第一次达到阈值的最短前缀 |
| seed | 可选有符号 64 位整数。不传时每个采样请求生成新种子 |
| n | 只支持 1。多候选会返回 HTTP 400 |
| chat_template_kwargs / add_generation_prompt | 后者默认 true。模板内 enable_thinking 的布尔值覆盖服务默认值，见[思考开关](reasoning.md#是否生成思考) |
| stream / stream_options.include_usage | 默认关闭。SSE 可请求末尾用量 |
| stop / ignore_eos | 支持停止字符串或非空字符串列表。忽略 EOS 不取消输出长度上限 |
| user | 可选非空字符串，仅用于在租户内部继续隔离缓存，不能证明身份 |
| cache_salt | 可选，1–256 字符的非空字符串。仅在启用共享模式、同租户、同 user 且同盐时复用 |
| logprobs / top_logprobs | 仅非流式、输出上限为 1。返回过滤和温度缩放前的原始模型对数概率。启用 logprobs 后默认返回 1 个，top_logprobs 可取 1–20，见 Frontend.probabilities |
| skip_special_tokens | 默认 true，影响输出解码 |
| enable_reasoning_parser | 聊天请求顶层布尔值。开启后，正文留在 content，思考增量同时提供 reasoning 和 reasoning_content |
| include_reasoning | 设为 false 时优先隐藏思考，禁止同时请求 logprobs。单独传入会开启解析，详见[选项组合](reasoning.md) |
| tools | function 与文本 custom，最多 128 个。详见[工具协议](tool_calling.md) |

这是 OpenAI 风格接口子集。路由不匹配、批量 prompt、已知参数的非法类型或值仍返回 400。超额请求返回 429，非流式队列超时返回 504，已经开始的流通过错误事件结束。服务未内置 TLS。

重叠停止词以最早完成的匹配为准，同时匹配时取最长。用量包含完成停止词的最后一个 token，不计同一轮的后续词。正常的单词可能跨多个 token，UTF-8 在结束时刷新，残缺码点按替换字符处理。收到 error 或缺少 [DONE] 的流应按失败处理，即使 HTTP 状态已经为 200。

## 未知参数与日志

`/chat/completions`、`/completions` 和 `/tokenize` 会在鉴权和准入后忽略未知请求参数。`repetition_penalty`、`logit_bias` 和 `stop_token_ids` 等暂不生效。服务会先移除未知字段，再检查已知字段。例如 `"n":2`、非法的 `reasoning_effort`、缺少必填结构或已知选项互斥仍会使该请求返回 HTTP 400，进程继续服务。

[参数过滤](../qweninfer/api/protocol.py)覆盖请求顶层、`chat_template_kwargs`、`stream_options`、结构化输出选项及工具定义和选择的选项。不会把消息正文、JSON Schema 内的属性名或工具调用实参当作 API 选项过滤。`chat_template_kwargs` 识别 `enable_thinking`、`preserve_thinking`、`add_vision_id` 和 `reasoning_effort`。

[日志写入](../qweninfer/api/unsupported.py)在工作线程执行，日志在首次遇到未知字段时创建。宿主机文件为 `$QWENINFER_HOME/logs/unsupported-params.log`，未设置安装目录时位于 `~/.local/share/qweninfer/logs/`。容器内对应 `/data/logs/unsupported-params.log`。

- 每行是一个 UTF-8 JSON 对象，含 UTC 时间、`ERROR`、事件名、接口路径、未知字段名。嵌套字段保留所属选项路径。单个字段名最多记录 128 个字符，超过 64 个字段时分多行。不会记录请求体、字段值或认证头。
- 每文件最多 100 MiB（104,857,600 字节）。下一条完整记录放不下时，当前文件改名为 `.1`，上一份 `.1` 变成 `.2`，覆盖原 `.2`。含当前文件最多 3 份。并发请求在写入与轮转时共用目录锁。日志目录或磁盘不可写时，服务向标准错误报告写入失败，继续处理请求，下次遇到未知字段再尝试写入。

## 工具调用

仅限聊天接口。工具定义、选择和历史在 /tokenize 与 /chat/completions 使用同一份处理逻辑。普通文本补全 /completions 不接受工具选项。

| 请求选项 | 支持范围 |
|---|---|
| tool_choice | 默认有工具时 auto，无工具时 none。另支持 required、命名工具、allowed_tools |
| parallel_tool_calls | 布尔值，默认 true。设为 false 后，单轮最多生成一个调用 |
| function.strict | 严格对象须关闭额外字段，列出全部必填参数。输出按 Schema 校验 |
| messages | 助手历史可携带 tool_calls。每个调用都要用 role=tool、相同 tool_call_id 回填一次 |
| chat_template_kwargs | 默认跟随服务思考开关，显式指定 enable_thinking 可覆盖本次请求 |
| stream | true 时用 delta.tool_calls 和 index 增量拼接，同一响应最多有一个正常结束标记 |

参见[端到端调用示例](../examples/tool_calling.py)与[协议说明](tool_calling.md)。服务不会执行外部工具。

## 断连与慢客户端

[HTTP 服务](../qweninfer/api/server.py)对在途请求限流，满载返回 429。读取请求体超时返回 408，等待调度超时返回 504。已开始的 SSE 在仍能写入时发送错误对象、`finish_reason="error"` 和单个 `[DONE]`。客户端须把缺少结束事件、传输中断或明确的错误都当作失败。即使看到了部分工具参数也不能执行。

[连接监测](../qweninfer/api/transport.py)在断连后取消处理任务。等待中的请求从调度队列或热更等待列表移除，设备已经借用的 KV 页和槽位在该步返回后释放。已完成的可复用前缀可以保留，活动页、共享引用和空闲缓存页在指标中分别统计。

| 环境变量 | 模块启动参数和默认值 | 含义 |
|---|---|---|
| `MAX_PENDING_CHUNKS` | `--max-pending-chunks 64` | 每个请求最多积压的已验证输出批次数，达到上限后再入队会终止该请求 |
| `WRITE_TIMEOUT` | `--write-timeout 15` | 单次阻塞写入上限，秒。超时后中止连接 |
| `QUEUE_TIMEOUT` | `--queue-timeout 60` | 读取正文和入队等待分别使用该上限，秒 |

流式套接字请求 64 KiB 的发送缓冲区。实际容量由操作系统决定。写超时从写入阻塞计算，客户端停止读取到阻塞之间还会经过缓冲时间。用 `/metrics` 观察 `engine:client_disconnects_total`、`engine:slow_clients_total`、`engine:io_timeouts_total` 和 `engine:output_errors_total`。同一慢客户端可能同时触发积压与写超时。

## 原生启动选项

- 宿主机 `./start.sh` 默认传入 `--single-tenant`，只适合受信任的独占环境。传 `--tenant-keys PATH` 时读取 Bearer 密钥到租户名的 JSON 映射，并停用隐式单租户。`./start.sh --no-single-tenant` 可使用匿名隔离模式。直接启动 Python 模块时，仍需显式传入 `--single-tenant` 或 `--tenant-keys PATH` 才能跨请求复用前缀。
- `--max-inflight 64` 限制总在途调用，`--queue-timeout 60` 是等待队列的最长时间，`--health-timeout 10` 是单步未返回时的就绪阈值，单位均为秒。

宿主机脚本的参数和环境变量见[启动配置](installation.md#复现推理配置)。以下是容器内直接启动 Python 模块时的参数，完整列表可执行 `python3 -m qweninfer --help`。

- `--api-prefix PATH` 配置[全部路由](#八个路由)，单个实例只接受当前这一组路径。
- `--enable-thinking` / `--no-enable-thinking` 控制聊天服务的默认思考模式。默认关闭，显式请求优先。
- `--model`、`--cache`、`--plan` 分别指定权重、专属缓存和执行计划。
- `--dram-mib auto|N` 默认 `auto`，`--ssd-mib auto|N` 默认 `0`。容量为 TP4 合计，0 禁用对应层。单独传 `--ssd-dir` 不会开启 SSD。`usage.prompt_tokens_details.cached_tokens` 汇总真正跳过的前缀，不区分来源。分层命中、容量和未完成换出见 [KV 缓存池指标](kv_pool.md#指标)。
- `--pages 6849` 设置每卡共享逻辑页池。`--prefix-checkpoints 16` 指定只读前缀帧数，0 或 `--no-enable-prefix-caching` 关闭前缀复用。帧数增加会占用额外 HBM。
- `--chunk 18432` 是预填充调度上限，常规整块为 16384。`--width 32` 为最大验证宽度，实际步长由 policy.py 决定。`--width 1` 逐词生成。
- `--no-prime` 跳过 90 种常用形状的预热，`--eager` 关闭图回放。`--trace` 打印逐步骤记录，正式计时关闭。
- `--media-root` 设置本地图片根目录。
