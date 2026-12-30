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

`chat_template_kwargs.enable_thinking` 控制模型是否生成思考。普通聊天默认开启，启用工具时默认关闭。若要求模型不花生成预算思考，设置 `enable_thinking=false`。`include_reasoning=false` 仅隐藏思考内容，仍会消耗生成时间和 token。请求允许的总长度和 usage 统计不变，两份别名不会重复计费。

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
