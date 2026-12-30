# 接口、参数和边界

以发布版 `app/candidates/18_tool_calling/engine/server.py` 的 `Service.app` 和 `Service.generate` 为准。服务器只监听 `127.0.0.1`，以下命令在宿主机执行。默认 19094 来自发布脚本，直接运行 Python 模块且省略端口时默认 19090。模型权重为 Qwen3.8-27B，API 别名沿用 `qwen3.6`。

## 八个路由

| 方法 | 路径 | 输入和结果 |
|---|---|---|
| GET | `/live` | 进程及驱动任务存活为 200，驱动不可用为 503 |
| GET | `/health` | 200 就绪，503 未就绪。含 ready、reason、busy_seconds、模型、前向库 revision、策略 policy、累计步数 steps、热更状态 updating 与 last_update |
| GET | `/v1/models` | 单个模型的 ID 和最大总长度 131072 |
| GET | `/metrics` | 文本指标，含 KV 页数、活动比例、等待数、前缀命中、投机接受、回放、内存分配 |
| POST | `/tokenize` | 输入 messages 或 prompt，返回 tokens、count、max_model_len。模板和图像占位均计入 |
| POST | `/v1/chat/completions` | messages，非流式读取 choices[0].message.content，流式读取 delta.content |
| POST | `/v1/completions` | 一条 prompt 字符串或一维 token ID 数组，读取 choices[0].text。字符串按原文分词，ID 直接送入引擎 |
| POST | `/reset_prefix_cache` | 多租户模式返回 403。其他模式空闲时返回 {"ok":true}。有活动、排队、热更请求时返回 HTTP 409。清空目录不重置累计计数 |

字段必须符合 JSON 类型，不能将字符串当作布尔值。top_k 和 top_p 各自的两种拼写只能传一种。两个生成路由均支持流式和非流式采样。使用 [采样示例](#直接调用) 复现。未提供 temperature 时保持 C10 的默认贪心行为。

## 直接调用

以下示例用于匿名或可信单租户部署。多租户模式在分词和生成请求中增加 Authorization 头，值为 Bearer、一个空格及本租户的密钥。密钥从私密配置读取，不随包提供。缺失或错误返回 401。管理端点只应暴露给运维方。

```bash
url=http://127.0.0.1:19094
curl -fsS "$url/health"
curl -fsS "$url/v1/models"
curl -fsS "$url/metrics" | grep -E 'cache_config|cache_usage|num_requests|prefix_cache|replayed_positions'
curl -fsS "$url/tokenize" -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"你好"}],"chat_template_kwargs":{"enable_thinking":false}}'
curl -fsS "$url/v1/completions" -H 'Content-Type: application/json' \
  -d '{"prompt":"The capital of France is","max_tokens":1,"logprobs":true,"top_logprobs":5}'
curl -fsSN "$url/v1/chat/completions" -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.6","messages":[{"role":"user","content":"解释前缀缓存"}],"temperature":0,"max_tokens":128,"stream":true,"stream_options":{"include_usage":true},"chat_template_kwargs":{"enable_thinking":false}}'
```

SSE 响应以 `data: [DONE]` 结束。一次推送可能包含多个已验证 token。若请求用量，结束前另发带 usage 和空 choices 的事件。非流式响应直接带 usage，含 prompt_tokens、completion_tokens、total_tokens 和 prompt_tokens_details.cached_tokens。

**本地图片**。宿主机启动前设置 `export MEDIA_ROOT=/data/images`，把 PNG 放在该目录并将其以相同绝对路径只读挂载。容器内直接启动也要传入同名环境变量。

```bash
curl -fsS http://127.0.0.1:19094/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"file:///data/images/demo.png"}},{"type":"text","text":"描述图片"}]}],"temperature":0,"max_tokens":128,"chat_template_kwargs":{"enable_thinking":false}}'
```

可在同一 content 数组放多张静态图片。也支持 `data:image/png;base64,...`，无需挂载。禁止 HTTP(S) 图片和越出媒体目录的路径。本地文件最大 32 MiB，HTTP 请求体最大 64 MiB。自动缩放、图像占位展开与三轴位置计算见 `engine/vision.py`。原生编码器单图最多 65536 个 patch。没有视频、音频或外站拉取功能。

**重置**只在隔离实例或明确可清空时执行，影响实例中所有缓存作用域。

```bash
curl -fsS -X POST http://127.0.0.1:19094/reset_prefix_cache
```

## 请求字段

| 字段 | 服务行为 |
|---|---|
| model | 可省略。显式指定必须是 qwen3.6 |
| messages / prompt | 只传一项。消息列表按权重自带的 chat_template.jinja 渲染。文本补全不自动加聊天模板 |
| max_completion_tokens / max_tokens | 前者优先，必须为正整数。默认最多 1024 且不超过剩余上下文 |
| temperature | 默认 0 走贪心，正有限值启用随机采样 |
| top_k / topK | 默认 -1，-1 或 0 表示不限，1 到 248077 按分数截断，同分按 ID 升序。1 走贪心 |
| top_p / topP | 默认 1，范围 (0,1]。归一化后保留累计概率第一次达到阈值的最短前缀 |
| seed | 可选有符号 64 位整数。不传时每个采样请求生成新种子 |
| n | 只支持 1。多候选会返回 HTTP 400 |
| chat_template_kwargs / add_generation_prompt | 传给模板，后者默认 true。关闭思考用 enable_thinking=false |
| stream / stream_options.include_usage | 默认关闭。SSE 可请求末尾用量 |
| stop / ignore_eos | 支持停止字符串或非空字符串列表。忽略 EOS 不取消输出长度上限 |
| user | 可选非空字符串，仅用于在租户内部继续隔离缓存，不能证明身份 |
| cache_salt | 可选，1–256 字符的非空字符串。仅在启用共享模式、同租户、同 user 且同盐时复用 |
| logprobs / top_logprobs | 仅非流式、输出上限为 1。返回过滤和温度缩放前的原始模型对数概率。启用 logprobs 后默认返回 1 个，top_logprobs 可取 1–20，见 Frontend.probabilities |
| skip_special_tokens | 默认 true，影响输出解码 |
| tools | function 与文本 custom，最多 128 个。详见[工具协议](TOOL_CALLING.md) |

这是 OpenAI 风格接口子集。未知顶层字段、路由不匹配、批量 prompt、惩罚、logit_bias、stop_token_ids、response_format 等返回 400。chat_template_kwargs 仅接受 enable_thinking、preserve_thinking、add_vision_id 和 reasoning_effort。超额请求返回 429，非流式队列超时返回 504，已经开始的流通过错误事件结束。服务未内置 TLS。

重叠停止词以最早完成的匹配为准，同时匹配时取最长。用量包含完成停止词的最后一个 token，不计同一轮的后续词。正常的单词可能跨多个 token，UTF-8 在结束时刷新，残缺码点按替换字符处理。收到 error 或缺少 [DONE] 的流应按失败处理，即使 HTTP 状态已经为 200。

## 工具调用

仅限聊天接口。工具定义、选择和历史在 /tokenize 与 /v1/chat/completions 使用同一份处理逻辑。普通文本补全 /v1/completions 不接受工具选项。

| 请求选项 | 支持范围 |
|---|---|
| tool_choice | 默认有工具时 auto，无工具时 none。另支持 required、命名工具、allowed_tools |
| parallel_tool_calls | 布尔值，默认 true。设为 false 后，单轮最多生成一个调用 |
| function.strict | 严格对象须关闭额外字段，列出全部必填参数。输出按 Schema 校验 |
| messages | 助手历史可携带 tool_calls。每个调用都要用 role=tool、相同 tool_call_id 回填一次 |
| chat_template_kwargs | 工具启用时默认关闭思考，可显式开启。无工具请求沿用原有模板 |
| stream | true 时用 delta.tool_calls 和 index 增量拼接，同一响应最多有一个正常结束标记 |

参见[端到端调用示例](../tests/tool_chat.py)与[协议说明](TOOL_CALLING.md)。服务不会执行外部工具。

## 原生启动选项

- `--single-tenant` 只适合受信任的独占环境。多租户用 `--tenant-keys PATH` 读取 Bearer 密钥到租户名的 JSON 映射。两个选项互斥，均未传时不跨请求复用。
- `--max-inflight 64` 限制总在途调用，`--queue-timeout 60` 是等待队列的最长时间，`--health-timeout 10` 是单步未返回时的就绪阈值，单位均为秒。

发布包装入口接受 `--pages N`，也可用环境变量 `C18_PAGES`。其余开发参数使用 `python3 -m engine --help` 查看。

- `--model`、`--cache`、`--plan` 分别指定权重、专属缓存和执行计划。
- `--pages 6849` 设置每卡共享逻辑页池。`--prefix-checkpoints 16` 指定只读前缀帧数，0 或 `--no-enable-prefix-caching` 关闭前缀复用。帧数增加会占用额外 HBM。
- `--chunk 18432` 是预填充调度上限，常规整块为 16384。`--width 32` 为最大验证宽度，实际步长由 policy.py 决定。`--width 1` 逐词生成。
- `--no-prime` 跳过 90 种常用形状的预热，`--eager` 关闭图回放。`--trace` 打印逐步骤记录，正式计时关闭。
- `--media-root` 设置本地图片根目录。

## 组件替换

发布版的 `docker-run.sh start` 额外挂载已安装的候选到 `/engine`，宿主机可在**可写的测试副本**上运行如下命令。保留原文件，替换前确保新执行计划 ABI 为 57。下列文件均为宿主机上的可信本地文件。

```bash
src="$C18_DATA/app/candidates/18_tool_calling"
name="s4_${C18_TASK_ID:-qwen38_27b_c18}_native_4"
python3 "$src/tools/replace.py" "$name" "${PORT:-19094}" policy /path/to/policy.py
python3 "$src/tools/replace.py" "$name" "${PORT:-19094}" plan /path/to/plan.so
```

`tools/replace.py` 检查挂载来源和服务摘要，原子替换后向服务发 SIGHUP。服务隔离新请求、排空原队列、清空前缀目录。更换执行计划会清图并跑实际模型探针，失败则回退。策略变更检查合法调度范围。设备致命错误需重启。改过源码后安装校验会拒绝覆盖，恢复原文件或另建数据目录再安装。
