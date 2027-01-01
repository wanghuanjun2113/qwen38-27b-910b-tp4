"""OpenAI SDK checks against a dedicated instance. Only record lengths and digests."""

import argparse
import asyncio
import json

import openai
from jsonschema import Draft202012Validator

if __package__:
    from .endpoints import endpoint
    from .reasoning_live import (
        PARALLEL,
        PROMPT,
        SINGLE,
        TOOLS,
        check,
        named,
        request,
        validate,
    )
else:
    from endpoints import endpoint
    from reasoning_live import (
        PARALLEL,
        PROMPT,
        SINGLE,
        TOOLS,
        check,
        named,
        request,
        validate,
    )


def obj(**fields):
    return {
        "type": "object",
        "properties": fields,
        "required": list(fields),
        "additionalProperties": False,
    }


SCHEMAS = {
    "number": obj(answer={"type": "integer", "minimum": 40, "maximum": 50}),
    "nested": obj(
        status={"enum": ["yes", "no"]},
        record=obj(name={"const": "上海🌏"}, ok={"type": "boolean"}),
    ),
    "array": obj(
        values={
            "type": "array",
            "items": {"type": "integer", "minimum": 1, "maximum": 5},
            "minItems": 2,
            "maxItems": 4,
        }
    ),
    "literal": obj(msg={"const": "<think>literal</think> <tool_call> <|im_end|> 中文"}),
    "pattern": obj(tag={"type": "string", "pattern": "^[A-Z]{2}[0-9]{3}$"}),
    "refs": {
        **obj(value={"$ref": "#/$defs/node"}),
        "$defs": {"node": obj(id={"type": "integer"})},
    },
    "scalar": {"type": "integer", "minimum": 1, "maximum": 99},
    "nullable": obj(
        value={
            "anyOf": [
                {"type": "null"},
                {"type": "integer", "maximum": 99, "minimum": 0},
            ]
        }
    ),
    "enum": {"enum": ["red", "green", "blue"]},
    "whitespace": {"const": {"text": " a\tb\nc "}},
    "object": {"type": "object"},
    "thought": obj(answer={"const": 42}),
    "masked": obj(answer={"const": 42}),
    "penalty": obj(
        answer={"type": "integer", "minimum": 40, "maximum": 50},
        unit={"enum": ["a", "b"]},
    ),
}
SAMPLING = dict(temperature=0.8, top_k=40, top_p=0.95, seed=73019)
REPEAT = "Write the exact lowercase word apple 50 times with spaces. No punctuation."


def cases():
    for k, v in SCHEMAS.items():
        fmt = {
            "type": "json_schema",
            "json_schema": {"name": "result", "schema": v, "strict": True},
        }
        opts = dict(response_format=fmt)
        if k in ("array", "refs", "literal", "masked"):
            opts = {
                "structured_outputs": {"json": json.dumps(v) if k == "array" else v}
            }
        if k == "object":
            opts = {"response_format": {"type": "json_object"}}
        if k in ("thought", "masked"):
            opts.update(
                thinking_token_budget=7,
                reasoning_effort="low",
                include_reasoning=k == "thought",
            )
        if k == "penalty":
            opts.update(**SAMPLING, presence_penalty=-0.4, frequency_penalty=0.8)
        yield (
            "schema." + k,
            "Compute 17 + 25. Return only a JSON value. Use the key answer when appropriate.",
            opts,
        )
    for n in (0, 1, 2, 3, 4, 7, 8, 15, 31, 32, 33, 128):
        for show in (True, False):
            yield (
                f"budget.{n}.{show}",
                PROMPT,
                dict(
                    thinking_token_budget=n,
                    reasoning_effort="low",
                    include_reasoning=show,
                ),
            )
    for v in ("none", "minimal", "low", "medium", "high", "xhigh", "max"):
        yield "effort." + v, PROMPT, dict(reasoning_effort=v, thinking_token_budget=12)
    for n in (-1, None):
        yield (
            f"unlimited.{n}",
            PROMPT,
            dict(reasoning_effort="low", thinking_token_budget=n),
        )
    for n in (1, 2, 5, 10):
        yield (
            f"cap.{n}",
            PROMPT,
            dict(
                max_tokens=400,
                max_completion_tokens=n,
                thinking_token_budget=30,
                chat_template_kwargs={"enable_thinking": True},
                include_reasoning=False,
            ),
        )
    for name, p, f in [
        ("plain", 0, 0),
        ("presence", 2, 0),
        ("frequency", 0, 1),
        ("minus", -2, -2),
        ("both", 0.5, 0.3),
        ("sample", 0.8, -0.1),
        ("full", 0.2, 0.1),
    ]:
        opts = dict(
            reasoning_effort="none",
            max_completion_tokens=40,
            presence_penalty=p,
            frequency_penalty=f,
        )
        if name in ("sample", "full"):
            opts.update(SAMPLING)
            if name == "full":
                opts["top_k"] = -1
        yield "penalty." + name, REPEAT, opts
    for parallel in (False, True):
        for show in (False, True):
            yield (
                f"tool.{parallel}.{show}",
                PARALLEL if parallel else SINGLE,
                dict(
                    tools=TOOLS,
                    tool_choice="required" if parallel else named("get_weather"),
                    parallel_tool_calls=parallel,
                    reasoning_effort="low",
                    thinking_token_budget=8,
                    include_reasoning=show,
                    presence_penalty=0.1,
                ),
            )
    yield (
        "incomplete",
        PROMPT,
        dict(max_completion_tokens=2, structured_outputs={"json": SCHEMAS["nested"]}),
    )


def verify(name, opts, result, row, ids):
    text, reason, calls, end, usage = result
    if name.startswith("schema."):
        key = name.split(".")[1]
        check(end == "stop" and not calls, "schema termination")
        obj = json.loads(text)
        Draft202012Validator(SCHEMAS[key]).validate(obj)
        check(bool(reason) == (key == "thought"), "wrong thought exposure")
        if key in ("thought", "masked"):
            check(row["reasoning_tokens"] <= 7, "structured budget")
    elif name.startswith("cap."):
        check(
            end == "length" and not text and not reason and not calls,
            "hidden truncation",
        )
        check(
            usage[1] == row["reasoning_tokens"] == opts["max_completion_tokens"],
            "total cap",
        )
    elif name.startswith("tool."):
        check(row["reasoning_tokens"] <= 8, "tool budget")
        validate(
            result,
            "show" if opts["include_reasoning"] else "hide",
            ["Paris", "Tokyo"] if opts["parallel_tool_calls"] else ["Paris"],
            ids,
        )
    elif name.startswith("penalty."):
        check(
            end in ("length", "stop") and text and not reason and not calls,
            "penalty termination",
        )
    elif name == "incomplete":
        check(end == "length" and usage[1] == 2, "partial JSON claimed complete")
    else:
        budget = opts.get("thinking_token_budget")
        if budget is not None and budget >= 0:
            n = row["reasoning_tokens"]
            check(0 <= n <= budget and n < usage[1], "thought budget")
            check(
                bool(reason) == bool(n and opts.get("include_reasoning", True)),
                "visibility",
            )
        if name == "effort.none":
            check(not reason and row["reasoning_tokens"] == 0, "thinking not disabled")
        check(end == "stop" and text.strip() == "42", "math answer")


async def run(port, width):
    ids = set()
    slots = asyncio.Semaphore(8)
    rows = []
    async with openai.AsyncOpenAI(
        base_url=f"http://127.0.0.1:{port}{endpoint('/v1')}",
        api_key="local",
        max_retries=0,
        timeout=120,
    ) as client:

        async def case(name, prompt, opts, stream):
            data = dict(
                messages=[dict(role="user", content=prompt)],
                temperature=0,
                max_completion_tokens=192,
            )
            data.update(opts)
            row = {"case": name, "stream": stream, "ok": False}
            async with slots:
                try:
                    result = await request(client, data, stream, row)
                    verify(name, data, result, row, ids)
                    row["ok"] = True
                except Exception as e:
                    row["error"] = type(e).__name__
            rows.append(row)
            print(json.dumps(row), flush=True)

        await asyncio.gather(
            *(case(*args, stream) for stream in (False, True) for args in cases())
        )

    def fields(row):
        return [
            row.get(k)
            for k in (
                "prompt",
                "completion",
                "reasoning_tokens",
                "reason_sha256",
                "content_sha256",
                "finish",
                "call_count",
            )
        ]

    matrix = {(r["case"], r["stream"]): r for r in rows}
    pairs = sum(
        fields(matrix[k, True]) == fields(matrix[k, False]) for k, _, _ in cases()
    )
    failures = [(r["case"], r["stream"]) for r in rows if not r["ok"]]
    changed = matrix["penalty.plain", False].get("content_sha256") != matrix[
        "penalty.frequency", False
    ].get("content_sha256")
    summary = dict(
        summary=True,
        width=width,
        checks=len(rows),
        pairs=pairs,
        failures=failures,
        frequency_effect=changed,
        ok=not failures and pairs * 2 == len(rows) and changed,
    )
    print(json.dumps(summary))
    if not summary["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--port", type=int, default=19094)
    args = parser.parse_args()
    asyncio.run(run(args.port, args.width))
