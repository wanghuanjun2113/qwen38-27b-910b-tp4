"""Isolated loopback tests for the reasoning and tool wire format.

python3 -Bu tests/integration/reasoning_live.py --width 32
The width is recorded, never set by this client. JSONL contains lengths and
digests only. No tool executes and no model output or HTTP body is logged.
"""

import argparse
import asyncio
import hashlib
import http.client
import json
import logging
import time

import openai

if __package__:
    from .endpoints import endpoint
    from .live_tools import TOOLS, decode, named
else:
    from endpoints import endpoint
    from live_tools import TOOLS, decode, named


ALIASES = ("reasoning", "reasoning_content")
SHOW = {"enable_reasoning_parser": True}
HIDE = {**SHOW, "include_reasoning": False}
PROMPT = "Calculate 17 + 25. Reply with only the number."
SINGLE = "Call get_weather once for Paris. Use city Paris."
PARALLEL = (
    "Call get_weather twice in parallel, once for Paris and once for Tokyo, "
    "in one response. Use the English city names."
)
SAMPLE = {"temperature": 0.7, "top_p": 0.95, "top_k": 40, "seed": 712}


class CheckFailure(Exception):
    pass


def check(condition, label):
    if not condition:
        raise CheckFailure(label)


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def body(prompt=PROMPT, thinking=True, **opts):
    kwargs = {"enable_thinking": thinking}
    if thinking:
        kwargs["reasoning_effort"] = "low"
    return {
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": 768,
        "chat_template_kwargs": kwargs,
        **opts,
    }


def tokenize(port, data):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=20)
    try:
        conn.request(
            "POST", endpoint("/tokenize"), json.dumps(data), {"Content-Type": "application/json"}
        )
        response = conn.getresponse()
        check(response.status == 200, "tokenize status")
        return json.load(response)["tokens"]
    finally:
        conn.close()


def reasoning(part):
    a, b = [part.get(k) for k in ALIASES]
    check(a == b and (a is None or isinstance(a, str)), "reasoning aliases differ")
    return a or ""


async def collect(wire, row):
    ident = finish = usage = None
    normal, thought, calls = [], [], []
    events = 0
    async with wire:
        async for chunk in wire:
            ident = ident or chunk.id
            check(ident and chunk.id == ident and not usage, "stream ID or terminal order")
            if not chunk.choices:
                check(finish and chunk.usage, "missing final usage")
                usage = chunk.usage
                continue
            check(
                len(chunk.choices) == 1 and not finish and not chunk.usage,
                "choice after finish",
            )
            choice = chunk.choices[0]
            part = choice.delta.model_dump(exclude_none=True)
            text = part.get("content", "")
            segment = reasoning(part)
            if segment:
                check(
                    not calls and not any(x.strip() for x in normal),
                    "reasoning after answer",
                )
                events += 1
                thought.append(segment)
            normal.append(text)
            for patch in part.get("tool_calls", []):
                i = patch["index"]
                check(0 <= i <= len(calls), "tool index")
                if i == len(calls):
                    check(
                        patch.get("type") == "function" and patch.get("id"),
                        "tool header",
                    )
                    calls.append(
                        {
                            "id": patch["id"],
                            "type": "function",
                            "function": {"name": "", "arguments": ""},
                        }
                    )
                check(patch.get("id", calls[i]["id"]) == calls[i]["id"], "tool ID changed")
                for field in ("name", "arguments"):
                    calls[i]["function"][field] += patch.get("function", {}).get(field, "")
            finish = choice.finish_reason
    row["reasoning_chunks"] = events
    row["argument_calls"] = len(calls)
    return "".join(normal), "".join(thought), calls, finish, usage


async def request(client, data, stream, row):
    # extra_body carries request-level extensions, separately from chat_template_kwargs.
    kwargs = {"messages": data["messages"], "model": "qwen3.6", "stream": stream}
    if stream:
        kwargs["stream_options"] = {"include_usage": True}
    result = await client.chat.completions.create(
        **kwargs, extra_body={k: v for k, v in data.items() if k != "messages"}
    )
    if stream:
        text, thought, calls, end, usage = await collect(result, row)
    else:
        check(len(result.choices) == 1, "choice count")
        c = result.choices[0]
        m = c.message.model_dump(exclude_none=True)
        check(m["role"] == "assistant", "role")
        text, thought, calls, end, usage = (
            m.get("content", ""),
            reasoning(m),
            m.get("tool_calls", []),
            c.finish_reason,
            result.usage,
        )
    check(
        usage and usage.total_tokens == usage.prompt_tokens + usage.completion_tokens,
        "usage",
    )
    bound = data.get("max_completion_tokens",data.get("max_tokens"))
    check(0 < usage.completion_tokens <= bound, "token limit")
    if usage.completion_tokens_details is not None:
        row["reasoning_tokens"] = usage.completion_tokens_details.reasoning_tokens
    row.update(
        prompt=usage.prompt_tokens,
        completion=usage.completion_tokens,
        reason_length=len(thought),
        reason_sha256=digest(thought),
        content_length=len(text),
        content_sha256=digest(text),
        finish=end if end in ("stop", "length", "tool_calls") else "unexpected",
        call_count=len(calls),
    )
    return text, thought, calls, end, (usage.prompt_tokens, usage.completion_tokens)


def validate(result, mode, expected, ids):
    text, thought, calls, end, _ = result
    if mode == "raw":
        check(not thought and "</think>" in text, "legacy text changed")
        thought, text = text.split("</think>", 1)
        thought = thought.removeprefix("<think>")
    else:
        check(
            all(x not in t for x in ("<think>", "</think>") for t in (text, thought)),
            "reasoning marker",
        )
    check(
        bool(thought.strip()) == (mode in ("show", "raw")),
        "unexpected reasoning visibility",
    )
    if expected == "cut":
        check(end == "length" and not text and not calls, "truncated reasoning exposed")
        return
    check(
        "<tool_call>" not in text and "</tool_call>" not in text,
        "tool markup in answer",
    )
    if isinstance(expected, str):
        check(not calls and end == "stop" and text.strip() == expected, "final answer")
        return
    check(end == "tool_calls" and len(calls) == len(expected), "tool count or finish")
    cities = []
    for call in calls:
        check(call["id"] and call["id"] not in ids, "duplicate call ID")
        ids.add(call["id"])
        fn = call["function"]
        check(call["type"] == "function" and fn["name"] == "get_weather", "tool name")
        args = decode(fn["arguments"])
        check(set(args) == {"city"}, "tool parameters")
        cities.append(args["city"])
    check(sorted(cities) == sorted(expected), "wrong cities")


async def main(opts):
    records, reference, seen, token_ids = [], {}, set(), {}
    async with openai.AsyncOpenAI(
        base_url=f"http://127.0.0.1:{opts.port}{endpoint('/v1')}",
        api_key="local-probe",
        max_retries=0,
        http_client=openai.DefaultAsyncHttpxClient(trust_env=False, follow_redirects=False, timeout=90),
        timeout=90,
    ) as client:

        async def run(case, data, mode, stream, expected="42", group=None):
            row = {"case": case, "stream": stream, "width": opts.width, "ok": False}
            tick = time.monotonic()
            result = None
            try:
                if group in ("plain", "history"):
                    ids = await asyncio.to_thread(tokenize, opts.port, data)
                    check(ids == token_ids.setdefault(group, ids), "tokenized prompt changed")
                output = await request(client, data, stream, row)
                check(mode != "invalid", "expected rejection")
                validate(output, mode, expected, seen)
                text, thought, calls, _, usage = output
                if group in token_ids:
                    check(len(token_ids[group]) == usage[0], "token count differs from usage")
                if group:
                    if mode == "raw":
                        thought, text = text.split("</think>", 1)
                        thought = thought.removeprefix("<think>")
                        text = text.removeprefix("\n\n")
                    normalized = (text, [c["function"] for c in calls], usage)
                    control, prior = reference.setdefault(group, (normalized, thought))
                    check(normalized == control, "content, arguments or usage drift")
                    if mode in ("show", "raw"):
                        check(thought == prior, "reasoning drift")
                row["ok"] = True
                result = output
            except openai.APIStatusError as exc:
                row.update(
                    status=exc.status_code,
                    ok=mode == "invalid" and exc.status_code == 400,
                )
            except Exception as exc:  # noqa: BLE001 - Keep the complete probe matrix, redact SDK errors.
                # The SDK may put the full completion in the exception. Record
                # only a fixed test assertion or the exception type.
                row["failure"] = str(exc) if type(exc) is CheckFailure else type(exc).__name__
            row["seconds"] = round(time.monotonic() - tick, 3)
            print(json.dumps(row), flush=True)
            records.append(row)
            return result

        for stream in (False, True):
            for case, flags, mode in (
                ("legacy", {}, "raw"),
                ("explicit.off", {"enable_reasoning_parser": False}, "raw"),
                ("parsed", SHOW, "show"),
                ("parsed.hide", HIDE, "hide"),
                ("include.only", {"include_reasoning": True}, "show"),
                ("omit.only", {"include_reasoning": False}, "hide"),
                (
                    "both.off",
                    {"enable_reasoning_parser": False, "include_reasoning": False},
                    "hide",
                ),
                (
                    "off.include",
                    {"enable_reasoning_parser": False, "include_reasoning": True},
                    "raw",
                ),
            ):
                await run(case, body(**flags), mode, stream, group="plain")
            await run(
                "disabled.thinking",
                body(thinking=False, **SHOW),
                "hide",
                stream,
                group="no.thinking",
            )
            for visible in (True, False):
                flags = dict(SHOW, include_reasoning=visible)
                mode = "show" if visible else "hide"
                await run(
                    "length." + mode,
                    body(max_tokens=2, **flags),
                    mode,
                    stream,
                    "cut",
                    group="cut",
                )
                await run(
                    "sample." + mode,
                    body(**SAMPLE, **flags),
                    mode,
                    stream,
                    group="sample",
                )
                single = body(
                    SINGLE,
                    tools=TOOLS,
                    tool_choice=named("get_weather"),
                    parallel_tool_calls=False,
                    **flags,
                )
                await run("single." + mode, single, mode, stream, ["Paris"], group="single")
                multi = body(
                    PARALLEL,
                    tools=TOOLS,
                    tool_choice="required",
                    parallel_tool_calls=True,
                    **flags,
                )
                sample = await run(
                    "parallel." + mode,
                    multi,
                    mode,
                    stream,
                    ["Paris", "Tokyo"],
                    group="parallel",
                )
                if visible and sample:
                    history = {
                        "role": "assistant",
                        "content": sample[0] or None,
                        "tool_calls": sample[2],
                    }
                    codes = {"Paris": "OAK77", "Tokyo": "MAPLE39"}
                    responses = [
                        {
                            "role": "tool",
                            "tool_call_id": c["id"],
                            "content": codes[decode(c["function"]["arguments"])["city"]],
                        }
                        for c in reversed(sample[2])
                    ]
                    follow = "Return the two tool outputs in the order Paris then Tokyo, separated by a comma without spaces. Do not add anything else."
                    base = body(thinking=False, tools=TOOLS, tool_choice="none", **SHOW)
                    for label, keys in (
                        ("reasoning", ALIASES[:1]),
                        ("reasoning_content", ALIASES[1:]),
                        ("both", ALIASES),
                    ):
                        msg = dict(history, **{k: sample[1] for k in keys})
                        base["messages"] = [
                            *multi["messages"],
                            msg,
                            *responses,
                            {"role": "user", "content": follow},
                        ]
                        await run(
                            "history." + label,
                            base,
                            "hide",
                            stream,
                            "OAK77,MAPLE39",
                            group="history",
                        )
        for name, opts_bad in (
            ("string", {"enable_reasoning_parser": "true"}),
            ("integer", {"include_reasoning": 0}),
            ("null", {"include_reasoning": None}),
            (
                "hidden.logprobs",
                {"include_reasoning": False, "logprobs": True, "max_tokens": 1},
            ),
            (
                "aliases",
                {
                    "messages": [
                        {"role": "user", "content": "Hi"},
                        {
                            "role": "assistant",
                            "content": "Hello",
                            "reasoning": "left",
                            "reasoning_content": "right",
                        },
                        {"role": "user", "content": "42"},
                    ]
                },
            ),
        ):
            await run("invalid." + name, body(**opts_bad), "invalid", False)
        await asyncio.gather(
            *[
                run(
                    f"mixed.{i}",
                    body(thinking=i % 3 != 0, **(SHOW if i % 3 != 1 else HIDE)),
                    "show" if i % 3 == 2 else "hide",
                    bool(i % 2),
                    group="no.thinking" if i % 3 == 0 else "plain",
                )
                for i in range(9)
            ]
        )
    failed = [r["case"] for r in records if not r["ok"]]
    if len(records) != 54:
        failed.append("incomplete coverage")
    print(
        json.dumps(
            {
                "summary": True,
                "sdk": openai.__version__,
                "width": opts.width,
                "checks": len(records),
                "failed": failed,
                "ok": not failed,
            }
        )
    )
    return int(bool(failed))


if __name__ == "__main__":
    logging.disable(logging.CRITICAL)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, choices=(1, 32), required=True)
    parser.add_argument("--port", type=int, default=19094)
    raise SystemExit(asyncio.run(main(parser.parse_args())))
