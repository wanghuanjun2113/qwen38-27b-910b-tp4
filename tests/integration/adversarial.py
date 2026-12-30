"""Tool calling boundary probes with deterministic synthetic backend spans and loopback HTTP.

PYTHONPATH=<candidate> MODEL_DIR=<reference/sdk> python3 -B adversarial.py
No network tools, weights, or model execution. Cases test API translation only.
"""

import argparse
import asyncio
import json
import os
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from aiohttp.test_utils import TestClient, TestServer
from qweninfer.models.qwen38.frontend import Frontend
from qweninfer.api.server import Service

CHAT = "/v1/chat/completions"
NAME = {"type": "function", "function": {"name": "echo"}}
QUERY = {"role": "user", "content": "Evaluate this synthetic fixture."}
EOT = 248046
results = []


def tool(schema):
    return {
        "type": "function",
        "function": {
            "name": "echo",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {"s": schema},
                "additionalProperties": False,
                "required": ["s"],
            },
        },
    }


def call(s):
    return "<tool_call>\n<function=echo>\n<parameter=s>\n" + s + "\n</parameter>\n</function>\n</tool_call>"


def block(s, nest=False):
    args = {"s": s}
    arg = json.dumps(args) if nest else args
    return (
        "<tool_call>" + json.dumps({"name": "echo", "arguments": arg}, ensure_ascii=False) + "</tool_call>"
    )


def cases(extended=False):
    good = call("one")
    yield "basic", good, ["one"], {}
    yield "cn.utf8", call("🚟早安é"), ["🚟早安é"], {}
    yield "multiline", call('  001\n"quoted"\\\n'), ['  001\n"quoted"\\\n'], {}
    yield "json.quoted", block('A:"B \\ C'), ['A:"B \\ C'], {}
    yield "json.nested", block("中文", True), ["中文"], {}
    yield "json.tag", block("a </tool_call> b"), ["a </tool_call> b"], {}
    yield "json.nested.tag", block("a </tool_call> b", True), ["a </tool_call> b"], {}
    yield "json.single.tag", block("a </tool_call> b"), ["a </tool_call> b"], {"parallel_tool_calls": False}
    yield "xml.tool.tag", call("a </tool_call> b"), ["a </tool_call> b"], {}
    yield "xml.single.tag", call("a </tool_call> b"), ["a </tool_call> b"], {"parallel_tool_calls": False}
    yield "xml.inline.tag", call("a </parameter> b"), ["a </parameter> b"], {}
    yield (
        "xml.object.tag",
        call('{"x":"ok </parameter> yes"}'),
        [{"x": "ok </parameter> yes"}],
        {
            "schema": {
                "type": "object",
                "properties": {"x": {"type": "string"}},
                "additionalProperties": False,
                "required": ["x"],
            }
        },
    )
    for word in ["false", "007", "42", "hello"]:
        yield "nullable." + word, call(word), [word], {"schema": {"type": ["string", "null"]}}
    yield "nullable.null", call("null"), [None], {"schema": {"type": ["string", "null"]}}
    yield "xml.nan", call("NaN"), "invalid", {"schema": {"type": "number"}}
    yield "eos.retained", good, ["one"], {"skip_special_tokens": False}
    yield "malformed", "<tool_call><function=echo><parameter=s>unfinished", "invalid", {}
    yield "unknown", good.replace("function=echo", "function=unknown"), "invalid", {}
    yield "duplicate", good.replace("</parameter>", "</parameter><parameter=s>x</parameter>"), "invalid", {}
    yield "prefix.function", good.split("<function=echo>")[1], ["one"], {"tool_choice": NAME}
    yield "prefix.required", good.split("<tool_call>")[1], ["one"], {"tool_choice": "required"}
    yield "prefix.repeat", good, ["one"], {"tool_choice": NAME}
    yield "prefix.repeatfunc", good.split("<tool_call>")[1], ["one"], {"tool_choice": NAME}
    yield "prefix.repeatjson", block("one"), ["one"], {"tool_choice": NAME}
    yield "prefix.requiredjson", block("one")[11:], ["one"], {"tool_choice": "required"}
    yield "two", good + call("two"), ["one", "two"], {}
    yield "parallel.single", good + call("two"), ["one"], {"parallel_tool_calls": False}
    yield "parallel.alt_tokens", good + call("two"), ["one"], {"parallel_tool_calls": False, "char": True}
    yield "parallel.aligned", good + call("two"), ["one", "two"], {"char": True}
    yield "none", good, "text", {"tool_choice": "none"}
    yield "auto.plain", "Simple text: <tool_box>, <function>.", "text", {}
    yield "auto.literal", "The tag is <tool_call> in XML.", "text", {}
    yield "auto.inline", "A literal marker: " + chr(96) + "<tool_call>" + chr(96) + ".", "text", {}
    fence = chr(96) * 3
    quoted = "Example:\n" + fence + "xml\n" + good + "\n" + fence
    yield "auto.fenced", quoted, "text", {}
    yield "auto.fenced.single", quoted, "text", {"parallel_tool_calls": False}
    yield "auto.fenced.then", quoted + "\n" + call("two"), ["two"], {}
    yield "think.hidden", good + "</think>\nplain", "thought", {"think": True}
    yield "think.then", good + "</think>\n" + call("two"), ["two"], {"think": True}
    yield (
        "think.single",
        good + "</think>\n" + call("two"),
        ["two"],
        {"think": True, "parallel_tool_calls": False},
    )
    yield "think.explicit", "<think>" + good + "</think>\n" + call("two"), ["two"], {}
    yield "think.unclosed", good, "thought", {"think": True}
    yield "cut.in_header", "<tool_call>\n<func", "length", {"cut": True}
    yield "cut.in_value", good.split("</parameter>")[0], "length", {"cut": True}
    yield "cut.after_value", good.split("</function>")[0], "length", {"cut": True}
    yield "cut.second", good + "<tool_call><func", "length", {"cut": True}
    yield "stop.in_value", good, "invalid", {"stop": "one"}
    yield "stop.after_block", good + "STOP", ["one"], {"stop": "STOP"}
    yield "extra.trailing", good + "forgotten tail", "invalid", {}
    yield "json.unknown", '<tool_call>{"name":"bad","arguments":{}}</tool_call>', "invalid", {}
    yield "json.invalid", '<tool_call>{"name":"echo","arguments":{"s":NaN}}</tool_call>', "invalid", {}
    yield "json.nonstring", block(False), "invalid", {}
    yield (
        "json.duplicated",
        '<tool_call>{"name":"echo","arguments":{"s":"a","s":"b"}}</tool_call>',
        "invalid",
        {},
    )

    if not extended:
        return
    for name, quoted_example in (
        ("ticks", chr(96) + good + chr(96)),
        ("fence", "~~~xml\n" + good + "\n~~~"),
        ("longfence", chr(96) * 4 + "xml\n" + good + "\n" + chr(96) * 4),
    ):
        yield "quote." + name, quoted_example, "text", {"parallel_tool_calls": False}
    for name, value in (
        ("quoted", 'say "hi" </tool_call> end'),
        ("slash", "a\\</tool_call> b"),
        ("nested", '<tool_call>{"name":"echo"}</tool_call>'),
    ):
        yield "literal." + name, block(value), [value], {"char": True}
    yield "plain.utf8", "合成示例 Ω😎", "text", {"char": True}
    yield "plain.marker_suffix", "Prefix <tool_ca", "text", {}
    yield "plain.marker_words", "When you see <tool_call> or </tool_call>, explain the syntax.", "text", {}
    yield "xml.no_newline", good.replace("\n", ""), ["one"], {}
    yield "xml.crlf", good.replace("\n", "\r\n"), ["one"], {}
    yield "xml.empty", call(""), [""], {}
    yield "xml.quote", call('"one"'), ['"one"'], {}
    yield "xml.escape", call("a\\b\\c"), ["a\\b\\c"], {}
    yield "xml.surrounded", call("    "), ["    "], {}
    yield "xml.multitag", call("A <parameter=s> inside string"), ["A <parameter=s> inside string"], {}
    yield (
        "xml.newline.tag",
        call("line one\n</parameter>\nline two"),
        ["line one\n</parameter>\nline two"],
        {},
    )
    yield (
        "xml.quoted.tag",
        call("x </tool_call> y") + call("two"),
        ["x </tool_call> y"],
        {"parallel_tool_calls": False},
    )
    yield "eos.retained.single", good, ["one"], {"parallel_tool_calls": False, "skip_special_tokens": False}
    yield "eos.retained.parallel", good + call("two"), ["one", "two"], {"skip_special_tokens": False}
    yield (
        "nullable.anyOf",
        call("123"),
        ["123"],
        {"schema": {"anyOf": [{"type": "string"}, {"type": "null"}]}},
    )
    yield (
        "nullable.anyOfObject",
        call('{"foo":"bar"}'),
        ['{"foo":"bar"}'],
        {"schema": {"anyOf": [{"type": "string"}, {"type": "null"}]}},
    )
    yield (
        "thought.plain",
        "<think>" + good + "</think>\nThis is a test.",
        "thought",
        {"parallel_tool_calls": False},
    )
    yield (
        "thought.none",
        "</think>\n" + good,
        ["one"],
        {"think": True, "parallel_tool_calls": False, "char": True},
    )
    yield (
        "thought.required",
        "placeholder </think>\n" + good,
        ["one"],
        {"think": True, "tool_choice": "required"},
    )
    yield (
        "thought.nores",
        "placeholder </think>\nplain",
        "invalid",
        {"think": True, "tool_choice": "required"},
    )
    yield "json.unknown.choice", block("one").replace("echo", "bad"), "invalid", {"tool_choice": NAME}
    yield "json.double.tail", block("one") + "suffix", "invalid", {}
    yield (
        "json.invalid.unquoted",
        '<tool_call>{"name":"echo","arguments":{"s":null}}</tool_call>',
        "invalid",
        {},
    )
    yield "json.unpaired", "<tool_call>{", "invalid", {}
    yield "json.missing.close", block("one").split("</tool_call>")[0], "invalid", {}
    yield "xml.missing.close", good.split("</tool_call>")[0], "invalid", {}
    yield (
        "xml.repeated.func",
        good.replace("</function>", "</function><function=echo></function>"),
        "invalid",
        {},
    )
    yield "cut.in_json", block("one")[:-16], "length", {"cut": True}
    yield "cut.in_second_json", block("one") + block("two")[:-16], "length", {"cut": True}
    yield "cut.in_close", good[:-3], "length", {"cut": True, "char": True}
    yield "cut.exact", good, ["one"], {"cut": True}
    yield "cut.required", "<parameter=s>\n", "length", {"cut": True, "tool_choice": NAME}


class Fake:
    revision = "tool-boundary"

    def run(self, step):
        start = len(step.rows[0].out)
        n = 1 if step.prefill else min(self.width, step.lengths()[0])
        return [self.tokens[start : start + n]], None


def stream_events(wire):
    payload = [line[6:] for line in wire.splitlines() if line.startswith("data: ")]
    assert payload[-1:] == ["[DONE]"] and payload.count("[DONE]") == 1, "missing/duplicate DONE"
    parts = [json.loads(line) for line in payload[:-1]]
    assert len({x["id"] for x in parts}) == 1, "response ID changed"
    choices = [c for r in parts for c in r["choices"]]
    assert choices[-1].get("finish_reason") and not any(c["finish_reason"] for c in choices[:-1]), "finish"
    reason = choices[-1]["finish_reason"]
    errors = [r for r in parts if "error" in r]
    assert len(errors) == int(reason == "error"), "wrong error count"
    if errors:
        return reason, None, None, None, errors[0]["error"]
    assert sum("usage" in x for x in parts) == 1 and not parts[-1]["choices"], "invalid usage"
    by_index = {}
    for c in choices:
        for patch in c["delta"].get("tool_calls", []):
            key = patch["index"]
            assert 0 <= key <= len(by_index)
            rec = by_index.setdefault(key, {"id": "", "name": "", "args": ""})
            rec["id"] += patch.get("id", "")
            fn = patch.get("function", {})
            rec["name"] += fn.get("name", "")
            rec["args"] += fn.get("arguments", "")
    calls = list(by_index.values())
    text = "".join(c["delta"].get("content") or "" for c in choices)
    return reason, text, calls, parts[-1]["usage"], None


async def request(client, body, stream):
    async with client.post(CHAT, json=body) as response:
        if stream:
            assert response.status == 200, (response.status, await response.text())
            return stream_events(await response.text())
        d = await response.json()
        if "error" in d:
            return "error", None, None, None, {"status": response.status, **d["error"]}
        c = d["choices"][0]
        m = c["message"]
        calls = [
            {"id": v["id"], "name": v["function"]["name"], "args": v["function"]["arguments"]}
            for v in m.get("tool_calls", [])
        ]
        return c["finish_reason"], m["content"] or "", calls, d["usage"], None


def record(label, ok, **info):
    results.append((label, ok))
    print(json.dumps({"id": label, "ok": ok, **info}, ensure_ascii=False), flush=True)


async def check_history(client, front):
    def entry(i):
        return {
            "id": str(i),
            "type": "function",
            "function": {"name": "echo", "arguments": json.dumps({"s": str(i)})},
        }

    def reply(i):
        return {"role": "tool", "tool_call_id": str(i), "content": "response-" + str(i)}

    one = {"role": "assistant", "content": None, "tool_calls": [entry(1), entry(2)]}
    another = {"role": "assistant", "tool_calls": [entry(3)]}
    for label, history, want in [
        ("history.reverse", [one, reply(2), reply(1), another, reply(3)], 200),
        ("history.unpaired", [one, reply(1)], 400),
        ("history.duplicate", [one, reply(1), reply(1)], 400),
        ("history.unknown", [one, reply(3), reply(1)], 400),
    ]:
        r = await client.post(
            "/tokenize", json={"messages": [QUERY, *history], "tools": [tool({"type": "string"})]}
        )
        d = await r.json()
        ok = r.status == want
        if ok and want == 200:
            text = front.tokens.decode(d["tokens"], skip_special_tokens=False)
            ordered = [text.find("response-" + str(i)) for i in (1, 2, 3)]
            ok = ordered[0] >= 0 and ordered == sorted(ordered) and text.count("<function=echo>") == 3
        record(label, ok, status=r.status)


async def main(extended):
    front = Frontend(Path(os.environ.get("MODEL_DIR", "/model")))

    def ids(text):
        return front.tokens.encode(text, add_special_tokens=False).ids

    machine = Fake()
    server = Service(SimpleNamespace(pages=6849, width=7, chunk=4096), machine, front)
    client = TestClient(TestServer(server.app()))
    await client.start_server()
    task = asyncio.create_task(server.drive())
    try:
        await check_history(client, front)
        for label, source, want, overrides in cases(extended):
            opts = dict(overrides)
            schema = opts.pop("schema", {"type": "string"})
            think = opts.pop("think", False)
            tokens = [t for c in source for t in ids(c)] if opts.pop("char", False) else ids(source)
            if not opts.pop("cut", False):
                tokens += [EOT]
            machine.tokens = tokens
            for width in (1, 7):
                machine.width = width
                for stream in (False, True):
                    body = dict(
                        messages=[QUERY],
                        tools=[tool(schema)],
                        chat_template_kwargs={"enable_thinking": think},
                        stream=stream,
                        max_tokens=len(tokens),
                        stream_options={"include_usage": True},
                        **opts,
                    )
                    observation = {"width": width, "stream": stream, "expected": want}
                    try:
                        reason, text, calls, usage, error = await request(client, body, stream)
                        observation.update(finish=reason, call_count=len(calls or []))
                        if error:
                            observation.update(error=error)
                        if want == "invalid":
                            ok = reason == "error" and error.get("status", 502) == 502
                        elif want == "length":
                            ok = reason == "length" and not error and (stream or not calls)
                        elif want in ("text", "thought"):
                            ok = not calls and reason == "stop" and (want == "thought" or text == source)
                        else:
                            ok = reason == "tool_calls" and len(calls) == len(want)
                            if ok:
                                assert all(c["id"] and c["name"] == "echo" for c in calls)
                                assert len({c["id"] for c in calls}) == len(calls)
                                values = [json.loads(c["args"])["s"] for c in calls]
                                observation.update(values=values)
                                ok = values == want
                        if usage:
                            assert (
                                usage["prompt_tokens"] + usage["completion_tokens"] == usage["total_tokens"]
                            )
                            observation.update(tokens=usage["completion_tokens"])
                    except Exception as exc:  # noqa: BLE001 - retain every outcome
                        ok = False
                        observation.update(exception=type(exc).__name__, error=str(exc)[:180])
                    record(label, ok, **observation)
        record("health", (await client.get("/health")).status == 200 and not task.done())
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await client.close()
    failures = Counter(k for k, ok in results if not ok)
    print(json.dumps({"total": len(results), "failures": failures}))
    return int(bool(failures))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--extended",
        action="store_true",
        help="Add delimiter, Unicode, quoting and invalid-output controls",
    )
    raise SystemExit(asyncio.run(main(parser.parse_args().extended)))
