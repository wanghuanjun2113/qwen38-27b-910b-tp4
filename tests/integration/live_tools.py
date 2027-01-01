"""Developer probes for an isolated local Chat Completions server. No tools run.

Run in the pinned image: python3 -Bu live_tools.py --width 32 [--smoke]
--width records the launch configuration; this client does not change the server.
One JSON line per step including failures, then a summary. Exit 1 on any failure.
"""

import argparse
import asyncio
import json
import time
from collections import Counter

import openai

if __package__:
    from .endpoints import endpoint
else:
    from endpoints import endpoint


def obj(**fields):
    return {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}


def function(name, description, **fields):
    spec = {"name": name, "description": description, "strict": True, "parameters": obj(**fields)}
    return {"type": "function", "function": spec}


def named(name, kind="function"):
    return {"type": kind, kind: {"name": name}}


STRING = {"type": "string"}
WEATHER = function("get_weather", "Return current weather for a city.", city=STRING)
CLOCK = function("get_time", "Return current local time for a city.", city=STRING)
TOOLS = [WEATHER, CLOCK]
STATUS = function("get_status", "Return current service status. No arguments.")
ORDER = function(
    "order",
    "Place a test order, preserving all supplied values.",
    count={"type": "integer"},
    urgent={"type": "boolean"},
    colors={"type": "array", "items": {"type": "string", "enum": ["red", "blue"]}},
    address=obj(city=STRING),
)
CUSTOM = {
    "type": "custom",
    "custom": {
        "name": "echo_text",
        "description": "Takes the exact supplied plain text.",
        "format": {"type": "text"},
    },
}
PARIS = ("get_weather", {"city": "Paris"})
TOKYO = ("get_weather", {"city": "Tokyo"})
SYDNEY = ("get_time", {"city": "Sydney"})


def case(label, prompt, wanted, *, tools=TOOLS, choice="auto", parallel=True, **kwargs):
    return dict(
        label=label, prompt=prompt, wanted=wanted, tools=tools, choice=choice, parallel=parallel, **kwargs
    )


def cases(smoke):
    yield case("auto.plain", "Reply only SKY. No tool is relevant.", "SKY")
    yield case("auto.weather", "Use get_weather for current weather in Paris. city=Paris.", [PARIS])
    yield case("none", "Without calling a tool, reply only DIRECT.", "DIRECT", choice="none")
    yield case(
        "required", "Find local time for Sydney with get_time. city=Sydney.", [SYDNEY], choice="required"
    )
    yield case(
        "named",
        "Call get_weather once with city Paris.",
        [PARIS],
        choice=named("get_weather"),
        parallel=False,
    )
    yield case(
        "parallel.reverse",
        "Call get_weather twice in parallel, once for Paris and once "
        "for Tokyo, in one response. Use the English city names.",
        [PARIS, TOKYO],
        choice="required",
        follow="reverse",
    )
    if smoke:
        return
    yield case(
        "parallel.distinct",
        "In a single response call both tools in parallel. "
        "Call get_weather for Paris and get_time for Sydney.",
        [PARIS, SYDNEY],
        choice="required",
    )
    yield case(
        "single.serial",
        "Call get_weather for Paris and then Tokyo, one at a time. "
        "First call just Paris, wait for its result before calling Tokyo.",
        [PARIS],
        choice="required",
        parallel=False,
        follow="serial",
    )
    yield case(
        "allowed",
        "Look up current local time in Sydney.",
        [SYDNEY],
        choice={
            "type": "allowed_tools",
            "allowed_tools": {"mode": "required", "tools": [named("get_time")]},
        },
    )
    yield case(
        "empty",
        "Call get_status exactly once, without arguments.",
        [("get_status", {})],
        tools=[STATUS],
        choice=named("get_status"),
        parallel=False,
    )
    yield case(
        "strict.nested",
        "Call order with exactly this object: "
        '{"count":3,"urgent":false,"colors":["red","blue"],"address":{"city":"Paris"}}.',
        [("order", {"count": 3, "urgent": False, "colors": ["red", "blue"], "address": {"city": "Paris"}})],
        tools=[ORDER],
        choice=named("order"),
        parallel=False,
        helper=True,
    )
    yield case(
        "custom",
        "Use echo_text once with the exact input string ABC-123, no quotes.",
        [("echo_text", "ABC-123")],
        tools=[CUSTOM],
        choice=named("echo_text", "custom"),
        parallel=False,
    )
    yield case(
        "sampled.cjk",
        "只调用一次 get_weather，city 参数必须是中文“北京”。",
        [("get_weather", {"city": "北京"})],
        choice="required",
        sample=True,
    )
    yield case(
        "thinking", "Call get_weather once for Paris. Use city Paris.", [PARIS], choice="auto", think=True
    )
    yield case("invalid.name", "Test.", [], choice=named("missing"), negative=True)
    yield case("invalid.parallel", "Test.", [], parallel="false", negative=True)
    yield case(
        "invalid.orphan",
        "Test.",
        [],
        negative=True,
        extra=[{"role": "tool", "content": "result", "tool_call_id": "call_orphan"}],
    )


def check(value, message):
    if not value:
        raise ValueError(message)


def decode(text):
    def pairs(items):
        check(len(dict(items)) == len(items), "duplicate JSON key")
        return dict(items)

    def nonfinite(value):
        raise ValueError("invalid number " + value)

    return json.loads(text, object_pairs_hook=pairs, parse_constant=nonfinite)


def conforms(data, schema):
    # Independent, exact checks for the subset of strict schemas above.
    kind = schema["type"]
    if kind == "object":
        fields = schema["properties"]
        return (
            type(data) is dict
            and set(fields) == set(data)
            and all(conforms(data[k], v) for k, v in fields.items())
        )
    if kind == "array":
        return type(data) is list and all(conforms(v, schema["items"]) for v in data)
    return type(data) is {"string": str, "boolean": bool, "integer": int}[kind] and (
        "enum" not in schema or data in schema["enum"]
    )


def unpack(result, helper, row):
    check(result.object == "chat.completion" and result.id, "invalid completion")
    check(len(result.choices) == 1 and result.choices[0].index == 0, "invalid choices")
    choice = result.choices[0]
    msg = choice.message
    check(msg.role == "assistant", "assistant role missing")
    if helper:
        for item in msg.tool_calls or []:
            check(
                item.function.parsed_arguments == decode(item.function.arguments),
                "SDK parsed_arguments disagrees with JSON arguments",
            )
        row["sdk_parsed"] = True
    return result.id, choice.finish_reason, msg.model_dump(exclude_none=True), result.usage


async def collect(stream, row):
    ident = finish = usage = None
    text, calls, fragments = [], {}, Counter()
    async with stream:
        async for chunk in stream:
            check(chunk.object == "chat.completion.chunk" and chunk.id, "bad chunk")
            ident = ident or chunk.id
            check(ident == chunk.id and usage is None, "id changed or data after usage")
            if not chunk.choices:
                check(finish and chunk.usage is not None, "unexpected empty choices")
                usage = chunk.usage
                continue
            check(chunk.usage is None, "usage must be in a final standalone chunk")
            check(len(chunk.choices) == 1 and not finish, "unexpected choice after finish")
            c = chunk.choices[0]
            check(c.index == 0 and c.delta.role in (None, "assistant"), "bad choice metadata")
            text.append(c.delta.content or "")
            for item in c.delta.tool_calls or []:
                patch = item.model_dump(exclude_none=True)
                i = patch["index"]
                check(type(i) is int and 0 <= i <= len(calls), "bad tool index")
                if i not in calls:
                    kind = patch.get("type")
                    check(kind in ("function", "custom") and patch.get("id"), "bad tool header")
                    calls[i] = {"id": patch["id"], "type": kind, kind: {}}
                call = calls[i]
                kind = call["type"]
                check(
                    patch.get("id", call["id"]) == call["id"] and patch.get("type", kind) == kind,
                    "tool id/type changed",
                )
                key = "arguments" if kind == "function" else "input"
                for field in ("name", key):
                    value = patch.get(kind, {}).get(field)
                    if value is not None:
                        check(type(value) is str, "non-text delta")
                        call[kind][field] = call[kind].get(field, "") + value
                        if field == key and value:
                            fragments[i] += 1
            finish = c.finish_reason
    row["fragments"] = dict(fragments)
    msg = {"role": "assistant", "content": "".join(text) or None}
    if calls:
        msg["tool_calls"] = list(calls.values())
    return ident, finish, msg, usage


def verify(s, result, row, seen):
    ident, reason, msg, usage = result
    row.update(response_id=ident, finish=reason)
    check(ident and ident not in seen, "missing or reused completion ID")
    seen.add(ident)
    check(
        usage
        and usage.prompt_tokens > 0
        and 0 < usage.completion_tokens <= row["budget"]
        and usage.total_tokens == usage.completion_tokens + usage.prompt_tokens,
        "usage invalid",
    )
    row["usage"] = usage.model_dump(exclude_none=True)
    text = msg.get("content") or ""
    check("<tool_call>" not in text and "</tool_call>" not in text, "unparsed tool markup")
    calls = msg.get("tool_calls") or []
    check(reason == ("tool_calls" if calls else "stop"), "wrong finish_reason: " + str(reason))
    row["calls"] = calls
    row["content"] = text.split("</think>")[-1][:300] if not s.get("think") else None
    check(s["parallel"] or len(calls) <= 1, "parallel=false violated")
    names = {t[t["type"]]["name"]: t for t in s["tools"]}
    choice = s["choice"]
    if isinstance(choice, dict):
        if choice["type"] == "allowed_tools":
            allow = choice["allowed_tools"]
            permitted = {x[x["type"]]["name"] for x in allow["tools"]}
            choice = allow["mode"]
        else:
            permitted = {choice[choice["type"]]["name"]}
            choice = "required"
    else:
        permitted = set(names) if choice != "none" else set()
    check(choice != "required" or calls, "required tool missing")
    values = []
    for call in calls:
        key, kind = call["id"], call["type"]
        check(type(key) is str and key and key not in seen, "missing or reused call ID")
        seen.add(key)
        fn = call[kind]
        name = fn["name"]
        check(name in permitted and names[name]["type"] == kind, "tool outside choice")
        if kind == "function":
            check(type(fn["arguments"]) is str, "arguments must be a string")
            args = decode(fn["arguments"])
            check(conforms(args, names[name][kind]["parameters"]), "strict schema violation")
        else:
            args = fn["input"]
            check(type(args) is str, "custom input must be a string")
        values.append((name, args))
    row["protocol"] = True
    want = s["wanted"]
    if isinstance(want, str):
        ok = not calls and want in text
    else:
        canonical = lambda x: json.dumps(x, sort_keys=True, ensure_ascii=False)
        ok = sorted(map(canonical, values)) == sorted(map(canonical, want))
    row.update(semantic=ok, expected=want, ok=ok)
    return dict(role="assistant", content=msg.get("content"), **({"tool_calls": calls} if calls else {}))


async def request(client, s, messages, row, seen):
    kwargs = {
        "model": "qwen3.6",
        "messages": messages,
        "tools": s["tools"],
        "tool_choice": s["choice"],
        "parallel_tool_calls": s["parallel"],
        "max_tokens": row["budget"],
        "temperature": 0,
        "extra_body": {"chat_template_kwargs": {"enable_thinking": bool(s.get("think"))}},
    }
    if s.get("sample"):
        kwargs.update(temperature=0.7, top_p=0.95, seed=712)
        kwargs["extra_body"]["top_k"] = 40
    api = client.chat.completions
    streaming = row["stream"]
    if streaming:
        kwargs["stream_options"] = {"include_usage": True}
    if s.get("helper"):
        if streaming:
            events = Counter()
            async with api.stream(**kwargs) as stream:
                async for event in stream:
                    events[event.type] += 1
                final = await stream.get_final_completion()
            row["sdk_events"] = dict(events)
            check(events["tool_calls.function.arguments.done"] == 1, "SDK tool done count")
        else:
            final = await api.parse(**kwargs)
        result = unpack(final, True, row)
    else:
        response = await api.create(**kwargs, stream=streaming)
        result = await collect(response, row) if streaming else unpack(response, False, row)
    check(not s.get("negative"), "invalid request accepted")
    return verify(s, result, row, seen)


async def scenario(client, s, stream, opts, stats, seen, phase):
    messages = [{"role": "user", "content": s["prompt"]}] + s.get("extra", [])
    for turn in range(1, 4):
        row = {
            "label": s["label"],
            "turn": turn,
            "stream": stream,
            "phase": phase,
            "width": opts.width,
            "budget": 2048 if s.get("think") else 384,
            "protocol": False,
            "semantic": None,
            "ok": False,
        }
        t0 = time.monotonic()
        try:
            msg = await request(client, s, messages, row, seen)
        except openai.APIStatusError as exc:
            expected = bool(s.get("negative")) and exc.status_code == 400
            row.update(status=exc.status_code, error=str(exc)[:500], protocol=expected, ok=expected)
        except Exception as exc:  # noqa: BLE001 - record SDK/parser failures and continue the matrix
            row.update(exception=type(exc).__name__, error=str(exc)[:500])
        row["elapsed_s"] = round(time.monotonic() - t0, 3)
        stats.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        if not row["ok"] or not s.get("follow"):
            return
        messages.append(msg)
        answers = {"Paris": "OAK77", "Tokyo": "MAPLE39"}
        for call in reversed(msg["tool_calls"]):
            city = decode(call["function"]["arguments"])["city"]
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": answers[city]})
        if s["follow"] == "serial":
            prompt = "Now call get_weather for Tokyo only."
            s = case(s["label"], prompt, [TOKYO], choice="required", parallel=False, follow="done")
        else:
            prompt = (
                "Return the two tool outputs in the order Paris then Tokyo, "
                "separated by a comma without spaces. Do not add anything else."
            )
            s = case(s["label"], prompt, "OAK77,MAPLE39", choice="none")
        messages.append({"role": "user", "content": prompt})


async def main(opts):
    stats, seen = [], set()
    modes = [True, False] if opts.mode == "both" else [opts.mode == "stream"]
    batch = list(cases(opts.smoke))
    async with openai.AsyncOpenAI(
        base_url=f"http://127.0.0.1:{opts.port}{endpoint('/v1')}",
        api_key="local-probe",
        max_retries=0,
        timeout=180,
        http_client=openai.DefaultAsyncHttpxClient(trust_env=False, follow_redirects=False, timeout=180),
    ) as client:
        for s in batch:
            for stream in modes:
                await scenario(client, s, stream, opts, stats, seen, "serial")
        if not opts.smoke:
            mixed = [
                s
                for s in batch
                if s["label"]
                in {
                    "auto.plain",
                    "required",
                    "none",
                    "named",
                    "sampled.cjk",
                    "parallel.distinct",
                    "empty",
                    "custom",
                }
            ]
            await asyncio.gather(
                *(
                    scenario(client, s, modes[i % len(modes)], opts, stats, seen, "mixed")
                    for i, s in enumerate(mixed)
                )
            )
    failures = [f"{r['label']}.{r['turn']}.{r['phase']}.{r['stream']}" for r in stats if not r["ok"]]
    print(
        json.dumps(
            {
                "summary": True,
                "sdk": openai.__version__,
                "width": opts.width,
                "checks": len(stats),
                "ok": not failures,
                "failed": failures,
                "protocol_failures": sum(not r["protocol"] for r in stats),
                "semantic_failures": sum(r["protocol"] and r["semantic"] is False for r in stats),
            }
        )
    )
    return int(bool(failures))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=19094)
    parser.add_argument("--width", choices=(1, 32), type=int, required=True)
    parser.add_argument("--mode", choices=("stream", "json", "both"), default="both")
    parser.add_argument("--smoke", action="store_true")
    raise SystemExit(asyncio.run(main(parser.parse_args())))
