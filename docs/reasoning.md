# Reasoning Parser

QwenInfer 可以把 Qwen3.8 输出的思考内容和最终回答分开。此功能只处理已提交的模型输出，适用于普通解码、投机解码、采样和工具调用。两个请求开关均位于 `/v1/chat/completions` 的 JSON 顶层。`/tokenize` 接受同样的聊天请求，文本补全 `/v1/completions` 不接受这两个开关。

## 选择输出方式

下表适用于普通聊天。指定有限思考预算或顶层推理强度时默认开启解析。JSON 约束会保持正文为 JSON，关闭解析时同时隐藏思考。[生成控制](generation.md)说明预算、强度和用量的关系。

| enable_reasoning_parser | include_reasoning | 响应 |
|---|---|---|
| 省略 | 省略 | 兼容旧版，模型原始文本放入 content |
| true | 省略或 true | 将思考片段同时放到 reasoning 和 reasoning_content，正文放到 content |
| 省略 | true | 启用解析，返回两个别名 |
| false | 省略或 true | 保留旧版原始文本 |
| 任意或省略 | false | 强制分离并隐藏思考，只输出正文及有效工具调用 |

两个字段仅接受 JSON 布尔值。显式隐藏优先，避免关闭解析后把思考原文回传到正文。隐藏时不输出两个思考字段，且不允许同时传 `logprobs=true`，避免从首词分数暴露内容。无思考片段时两个别名均可省略。它们表示相同的数据，客户端选择一个读取即可。

## 是否生成思考

默认关闭。`--enable-thinking` 改为默认开启，`--no-enable-thinking` 显式设为默认关闭。两个启动入口均支持，具体命令见[安装说明](installation.md#复现推理配置)。普通聊天、图文、工具和 JSON 约束按同一顺序选择模板。

1. 顶层 `enable_thinking` 与 `messages` 同级，取 JSON 布尔值。它优先于服务默认值、模板开关和 `reasoning_effort`。`false` 即使同时传 `high` 也关闭，`true` 即使同时传 `none` 也开启。开启时有效的顶层正向强度优先，其次是模板内强度，最后沿用模型模板默认值。非法类型或非法强度仍返回 400。
2. 省略顶层开关时，客户端可用顶层 `reasoning_effort`。`none` 关闭，`minimal`、`low`、`medium`、`high`、`xhigh`、`max` 开启。与显式模板参数冲突时返回 HTTP 400。
3. 未指定顶层开关或顶层强度时，模板内 `chat_template_kwargs.enable_thinking` 的布尔值优先。仅在模板内指定合法强度 `reasoning_effort`（`low`、`medium`、`xhigh`）也会启用思考。模板内有明确的 `enable_thinking=false` 时保持关闭。
4. 以上均未指定时使用服务启动值。只设思考预算、解析或可见性时仍使用这个默认值。`include_reasoning=false` 隐藏已生成的思考，仍消耗生成时间和 token。要关闭生成本身可用 `"reasoning_effort":"none"`。

[协议解析](../qweninfer/api/protocol.py)先处理请求级覆盖，[请求处理](../qweninfer/api/server.py)再在渲染前补齐服务默认值，`/tokenize` 和聊天请求使用相同结果。请求覆盖只对当前调用生效。

## 非流式

```bash
curl -fsS http://127.0.0.1:19094/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.6","messages":[{"role":"user","content":"计算 17+25，只输出数字。"}],"enable_reasoning_parser":true,"include_reasoning":true,"chat_template_kwargs":{"enable_thinking":true,"reasoning_effort":"low"},"temperature":0,"max_tokens":768}'
```

从 `choices[0].message.content` 读取正文。思考字段是 `choices[0].message.reasoning` 与 `choices[0].message.reasoning_content`。回传助手历史时可保留任一字段，或同时回传两个相同的值。字段值必须是字符串或 null，两个非 null 字符串不同时返回 400。模型模板只接收一份 `reasoning_content`，仍遵循 `preserve_thinking` 设置。

## 流式与 OpenAI Python SDK

在上面的请求中加 `"stream":true`，需要用量时再传 `"stream_options":{"include_usage":true}`。流中的每个思考增量都同时包含 `delta.reasoning` 与 `delta.reasoning_content`，正文通过 `delta.content` 传递。工具参数另按 `delta.tool_calls[].index` 重组。忽略仅含角色或空 choices 的事件，检查结束原因及 `[DONE]`。截断在思考段内部时，正文可以为空，结束原因为 `length`。

OpenAI Python SDK 可用 `extra_body` 传入两个开关。下面的[完整示例](../examples/reasoning.py)仅打印回答和已返回思考内容的字符数，避免把思考原文写到日志。

```bash
python3 examples/reasoning.py
python3 examples/reasoning.py --stream
python3 examples/reasoning.py --stream --hide
python3 examples/reasoning.py --no-thinking
```

## 投机解码和工具调用

[输出解析器](../qweninfer/api/reasoning.py)与[工具解析器](../qweninfer/api/tool_calling/parser.py)共用增量扫描状态。每个请求独立，预填充模板已包含思考起始标签时，解析器从生成的首 token 起进入思考状态。只有最外层思考结束后才允许工具调用。闭合标签后模板产生的一对换行会移除，保留其余缩进与换行。代码围栏、行内代码和工具参数中的字面标签按数据处理。

[调度器](../qweninfer/engine/scheduler.py)先验证投机跨度、处理 EOS 和长度边界，再交给解析器。单个片段可以先结束思考再开始工具调用。思考中的工具示例不会变成调用。无正文的工具响应可返回 `content=null`。只有收到合法 `finish_reason="tool_calls"` 后，客户端才应核验权限、执行函数并回填对应 `tool_call_id`。详见[工具调用](tool_calling.md)。

解析器按所支持的 Qwen 模板和结构标签划分通道，不能识别模型主动写在普通正文中的敏感信息。隐藏输出时，调用方同样需要保护自行传入的助手历史和工具结果。
