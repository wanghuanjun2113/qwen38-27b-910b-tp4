# QwenInfer 工具调用

服务实现 OpenAI Chat Completions 的 `tools` 协议。调用流程是客户端声明可用函数，模型生成调用，服务返回结构化参数，客户端确认并执行，再带原始消息和执行结果发起下一次请求。服务不持有业务系统的凭据，不执行模型生成的代码。可直接运行[客户端示例](../examples/tool_calling.py)，只会查询示例程序内置的演示温度表。

## 运行示例

在 Docker 宿主机或与服务共享回环网络的容器中使用 OpenAI Python SDK。固定镜像带有已验证的 `openai==3.72.0`。采用租户模式时先将客户自己的 Bearer 凭据放入客户端进程的 `OPENAI_API_KEY`，不要写入仓库。假设当前目录为源码仓库根目录。

```bash
python3 examples/tool_calling.py
python3 examples/tool_calling.py --stream
python3 examples/tool_calling.py --serial
python3 examples/tool_calling.py --stream --serial
```

下面示例展示有两个参数的调用。客户端应检查 `finish_reason`、ID、参数值和权限，再决定是否执行。示例使用无外部副作用的本地函数。

```python
import json
import os
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:19094/rest/netrsn/v1/netrsn-qwenlarge",
                api_key=os.getenv("OPENAI_API_KEY", "local"))
tools = [{
    "type": "function",
    "function": {
        "name": "add",
        "description": "Add two integers.",
        "strict": True,
        "parameters": {
            "type": "object",
            "properties": {"x": {"type": "integer"}, "y": {"type": "integer"}},
            "required": ["x", "y"],
            "additionalProperties": False
        }
    }
}]
messages = [{"role": "user", "content": "请使用 add 计算 17 与 25 的和。"}]
opts = dict(model="qwen3.6", messages=messages, tools=tools, temperature=0,
            max_tokens=256, parallel_tool_calls=False)
first = client.chat.completions.create(**opts, tool_choice="required").choices[0]
if first.finish_reason != "tool_calls" or len(first.message.tool_calls or []) != 1:
    raise RuntimeError("没有完整调用")
call = first.message.tool_calls[0]
if not call.id or call.type != "function" or call.function.name != "add":
    raise ValueError("未授权函数")
args = json.loads(call.function.arguments)
if set(args) != {"x", "y"} or any(type(v) is not int for v in args.values()):
    raise ValueError("参数错误")
messages.append(first.message)
messages.append({"role": "tool", "tool_call_id": call.id,
                 "content": str(args["x"] + args["y"])})
last = client.chat.completions.create(**opts, tool_choice="none",
                    extra_body={"chat_template_kwargs": {"enable_thinking": False}})
print(last.choices[0].message.content)
```

## 工具选择和参数

| 请求 | 服务行为 |
|---|---|
| 省略 `tool_choice` | 提供工具时默认 auto，没有工具时默认 none |
| `"none"` | 从模型模板中移除可用工具，返回普通内容，不解析调用 |
| `"auto"` | 模型可直接回答或返回一个及以上调用 |
| `"required"` | 必须请求一个或多个可用工具。生成不完整、触及上限或失败的响应不能用作调用 |
| `{"type":"function","function":{"name":"add"}}` | 只允许指定工具。若只需一次，同时设置 `parallel_tool_calls=false` |
| `{"type":"allowed_tools","allowed_tools":{"mode":"required","tools":[{"type":"function","function":{"name":"add"}}]}}` | 从已声明工具中选出子集，mode 为 auto 或 required |
| `parallel_tool_calls` | 默认 true，可在一次回答中调用不同工具或多次调用同一工具。false 在首个合法调用的结束位置停止，后续工作可放到下一轮 |
| `function.parameters` | JSON Schema 对象，支持数组、嵌套对象、本地引用和可空类型。最多声明 128 个工具，工具名唯一，长度为 1–64，允许英文字母、数字、下划线及短横线 |
| `function.strict` | true 要求每个对象都设置 `additionalProperties:false`，所有字段都列入 required。可选值可通过允许 null 表达 |
| `{"type":"custom","custom":{"name":"echo","format":{"type":"text"}}}` | 支持自定义自由文本输入。返回 `type=custom`、`custom.name` 和 `custom.input`。命名时使用 `{"type":"custom","custom":{"name":"echo"}}` |

`auto` 与 `required` 需要工具列表。返回前校验生成参数，含严格模式以及非严格模式中明确声明的类型、必填项和限制。非严格模式若 Schema 允许额外字段则保留。使用本地 JSON 引用，禁止远程解析。工具参数在解析后按 Schema 校验。[JSON 约束解码](generation.md)用于最终回答，不能与活跃工具放在同一轮，可在工具回填后设置 `tool_choice="none"` 再约束最终回答。接口以工具是否完整合法决定能否返回成功。自定义文法、旧式 functions/function_call、Responses API、内置远程工具及工具模式与 logprobs 组合均未提供。

## 流式和多轮

- `stream=true` 时，首先收到助手角色。工具调用在 `choices[0].delta.tool_calls` 里。首个分片给出 `index`、`id`、`type` 和工具名，同一 index 的 `function.arguments` 要按到达顺序拼接。切勿按 HTTP 分片单独解析参数或立即触发动作。
- 结束原因为 `tool_calls` 时才将完整参数字符串解码为 JSON。使用 `stream_options={"include_usage":true}` 会再收到一个 choices 为空的用量事件，最后为 `[DONE]`。流中有错误、缺结束事件、调用未闭合或因长度截断时，丢弃待执行调用。官方 SDK 的 `client.chat.completions.stream(...)` 也能聚合严格函数参数，见[测试客户端](../tests/integration/live_tools.py)。
- 多轮时带回整个 assistant 消息，包含原来的 `tool_calls` 和每个唯一 ID。对应每项追加一个 `{"role":"tool","tool_call_id":"原ID","content":"结果字符串"}`。同轮允许乱序回填，服务按 ID 校验并还原到模型模板的调用顺序。拒绝重复、缺失及未知 ID。函数历史参数兼容 JSON 字符串与对象。
- 新请求保留同一对话的完整历史。若允许模型接着调用工具，下一轮将 `tool_choice` 设为 auto。只需总结时设为 none。服务不托管会话。并行指一次生成多个调用。真正并行执行、重试与幂等由客户端负责。

## 推理与出错边界

[分词接口](api.md#八个路由)和聊天生成共用规范化和模板。工具请求遵循[服务默认值及请求开关](reasoning.md#是否生成思考)。可用 `chat_template_kwargs.enable_thinking` 覆盖本次调用。关闭思考时，强制调用会用 Qwen 标记预填充调用起始部分，因此这些 token 计入 prompt_tokens 和缓存键。输出用量统计后续实际提交的 token，包含模板分隔符。服务只将已通过目标模型验证的 token 交给解析器，单调用模式在首个完整调用处切断同一批次中多余的输出。

接口不会执行 Markdown 围栏、行内代码及思考区里的工具示例。需要分离或隐藏思考时使用[请求级推理解析](reasoning.md)，需要生成思考可使用 `reasoning_effort="low"`。Qwen 原生格式以标签分隔，没有可表示任意二进制的转义协议。对于不可信内容，调用方仍须独立验证，不应仅依赖模型输出或客户端提供的身份字段。

| 情形 | 结果 |
|---|---|
| 请求字段、历史、工具名或 Schema 不合法 | HTTP 400，入队前拒绝 |
| 模型输出未知工具、重复参数、参数类型错误或不完整结构 | 非流式 HTTP 502，已开启的 SSE 显式 error 与结束标志 |
| 输出达到长度上限且调用不完整 | `finish_reason=length`。不得执行部分结果 |
| 服务容量、排队、后端故障 | 使用原有的 429、504、503、500 和流式错误机制 |

普通文本、图像、采样、上下文与租户配置见 [API.md](api.md)。实际结果见[验证报告](performance.md)。
