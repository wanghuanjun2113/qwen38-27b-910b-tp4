# 生成参数与 JSON Schema

[聊天和文本补全接口](api.md#八个路由) 均支持两种惩罚、JSON 约束、逐词解码、投机解码、非流式与 SSE。思考参数用于聊天接口。模型别名沿用 `qwen3.6`，对应 Qwen3.8-27B-W8A8。

## 一个带思考预算的结构化请求

```bash
curl -fsS http://127.0.0.1:19094/rest/netrsn/v1/netrsn-qwenlarge/chat/completions \
  -H 'Content-Type: application/json' -d '{
    "model": "qwen3.6",
    "messages": [{"role": "user", "content": "计算 17+25，将整数结果放入 answer 字段。"}],
    "max_completion_tokens": 128,
    "reasoning_effort": "low",
    "thinking_token_budget": 16,
    "include_reasoning": false,
    "presence_penalty": 0.15,
    "frequency_penalty": 0.1,
    "temperature": 0,
    "response_format": {
      "type": "json_schema",
      "json_schema": {
        "name": "answer",
        "strict": true,
        "schema": {
          "type": "object",
          "properties": {"answer": {"type": "integer"}},
          "required": ["answer"],
          "additionalProperties": false
        }
      }
    }
  }'
```

`choices[0].message.content` 是可供 `json.loads` 读取的字符串。使用 OpenAI Python SDK 和 Pydantic 时，运行 [examples/controls.py](../examples/controls.py) 可直接读取 `message.parsed`。流式调用加 `"stream": true` 与 `"stream_options": {"include_usage": true}`，按到达顺序拼接 `delta.content`。文本补全接口拼接 `choices[0].text`。

只有未收到错误、结束原因为 `stop` 且流正常收到 `[DONE]` 时，才应把流式输出当作完整结果。`length` 表示已触及总上限，可能只返回 JSON 前缀。约束只保证结构和值域，不能保证答案语义正确。

## 参数如何组合

| 请求顶层字段 | 行为 |
|---|---|
| `max_completion_tokens` | 本次生成总上限，正整数，优先于 `max_tokens`。未设置时默认不超过 1,024 和剩余上下文。输入加上限最多 131,072。思考、闭合标记、正文、工具调用和实际生成的 EOS 共用预算 |
| `enable_thinking` | 自定义布尔字段，和 `messages` 同级，直接控制当前请求的思考开关。优先于推理强度和模板开关 |
| `thinking_token_budget` | 聊天中允许生成的思考 token 数。省略、`null` 或 `-1` 表示不限。预算耗尽时强制下一个 token 为 `</think>`，然后继续生成正文。闭合标记占用总预算。过短的思考预算可能打断推理并影响正文格式。只需直接回答时请关闭思考 |
| `reasoning_effort` | `none` 关闭思考。按当前权重模板，`minimal` 与 `low` 使用 low，`medium` 使用 medium，`high`、`xhigh` 与 `max` 使用 xhigh。未设顶层 `enable_thinking` 时，与 `chat_template_kwargs` 中已指定的开关或强度冲突会返回 400 |
| `include_reasoning` | `false` 隐藏思考，已经启用的思考仍消耗相应预算。`true` 配合解析会同时返回相同的 `reasoning` 和 `reasoning_content`，选择一个读取即可 |
| `presence_penalty` | 范围 [−2, 2]，默认 0。对已经生成过的每种 token 扣除一次指定分值 |
| `frequency_penalty` | 范围 [−2, 2]，默认 0。按照该 token 先前生成的次数扣分。负数鼓励重复 |

`thinking_token_budget=0` 在已开启思考的模板中立即生成闭合标记。若希望从模板开始就关闭思考，可直接用 `reasoning_effort="none"`。对指定有限预算或启用 JSON 约束的聊天请求，`usage.completion_tokens_details.reasoning_tokens` 给出思考 token 数，不重复计入 `completion_tokens`。隐藏思考、有限思考预算均不能与 `logprobs=true` 同时使用。

普通聊天默认关闭思考，`--enable-thinking` 可以改变默认值。仅设置预算不会改变思考开关。指定顶层推理强度或有限思考预算时默认开启解析，可用 `enable_reasoning_parser=false` 请求旧格式。显式隐藏总是优先。JSON 约束保持 `content` 为最终 JSON，禁用解析时思考不会混入正文。其他组合见[推理解析](reasoning.md)。

## 支持的结构化输出

- `response_format.type=json_schema` 接受上例的对象，名称由 1–64 个英文字母、数字、下划线和短横线组成。`strict` 可以省略，若提供必须是布尔值。两种模式都按所给 Schema 约束生成。要求精确字段集合时应显式声明 `required` 和 `additionalProperties: false`。
- `structured_outputs={"json": schema}` 接受同一份 Schema 对象或其 JSON 字符串。两种入口只能选一个。`response_format={"type":"json_object"}` 限制根类型为对象。`{"type":"text"}` 不启用约束。
- 支持对象、数组、枚举、常量、数值和长度范围、支持的正则表达式、联合类型和本地 `$ref` 等。Schema 限 64 KiB，禁止外部引用。以固定镜像中 llguidance 可编译且无警告的子集为准。格式错误、不可编译或有冲突的约束返回 400，成功结束前再次校验完整 JSON。
- JSON 聊天遵循[思考开关](reasoning.md#是否生成思考)。关闭时从第一个生成 token 开始约束。开启时先生成思考，再约束正文。
- 激活的工具调用、停止词、`ignore_eos=true`、`skip_special_tokens=false`、`logprobs=true` 与 JSON 正文约束互斥。工具参数沿用[工具调用校验](tool_calling.md)。可在处理完工具结果后传 `tool_choice="none"` 并请求结构化最终回答。

## 采样与投机验证

[控制状态](../qweninfer/engine/controls.py) 按请求统计已提交的输出 ID，排除 prompt、前缀命中和被拒绝的草稿。设某个 token 的历史次数为 `n`，对可用 token 计算 `score - frequency_penalty × n - presence_penalty × (n > 0)`，随后进行贪心选择或温度和 Top-K / Top-P 采样。原始分数为 BF16，扣分时使用双精度，平分时按 ID 升序排列。

[约束解码](../qweninfer/api/structured.py) 只在首次需要时创建词表，单独维护每个请求的语法状态。每一步都在选词前计算可用 token 位图。在已经验证的正文中，类似 `<think>` 的字符串只是数据。

普通批次沿用原 `execute` 入口。需要惩罚或逐步掩码的解码批次使用 [execute_controlled](../csrc/runtime/core.cpp) 和[全词表采样](../csrc/sampling/controls.hpp)。开启投机时，该批次每步验证一个已知草稿并计算后继词，只有匹配的前缀能提交。第二个位置使用可丢弃的语法副本和该草稿的临时计数。该路径会增加主机计算，混合批次中的普通请求也可能受影响。仅设置思考预算时，调度器在临近预算时缩短验证跨度，思考结束后恢复原策略。

接口语义参考 vLLM 的[结构化输出](https://docs.vllm.ai/en/latest/features/structured_outputs/)、[思考预算](https://docs.vllm.ai/en/latest/features/reasoning_outputs/)和[惩罚计算](https://github.com/vllm-project/vllm/blob/1c7be15f41b89f00af1dba0e09ff5e55c1f8e628/vllm/v1/worker/gpu/sample/penalties.py)。
