"""Synthetic Qwen reasoning compatibility and isolation checks.

Run from repository root with PYTHONPATH=. and MODEL_DIR set to the model
metadata directory. No device, network outside loopback, or model execution.
Each span is already verified. Synthetic labels are never sourced from users.
"""

import asyncio
import json
import os
import sys
import threading
from collections import Counter
from dataclasses import dataclass
from dataclasses import field as default_field
from pathlib import Path
from types import SimpleNamespace

from aiohttp.test_utils import TestClient, TestServer

from qweninfer.api.server import Service
from qweninfer.models.qwen38.frontend import Frontend

CHAT = "/v1/chat/completions"
EOT = 248046
QUERY = {"role": "user", "content": "Synthetic parser boundary fixture."}
SECRET = "R_PRIVATE_741Ω"
ANSWER = "RESULT_83"
OPEN, CLOSE = "<think>", "</think>"
TAGS = ("reasoning", "reasoning_content")
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "echo",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {"s": {"type": "string"}},
                "required": ["s"],
                "additionalProperties": False,
            },
        },
    }
]
SEEN = set()
COUNTS = Counter()
FAILED = Counter()


def call(value):
    return "<tool_call>\n<function=echo>\n<parameter=s>\n" + value + "\n</parameter>\n</function>\n</tool_call>"


@dataclass
class Fixture:
    name: str
    text: str
    think: str
    answer: str
    values: tuple = ()
    reason: str = "stop"
    char: bool = False
    truncate: bool = False
    options: dict = default_field(default_factory=dict)
    # Unclosed markup may be preserved inside the reasoning channel on truncation.
    partial: bool = False
    # For stop and serial-call cutoffs, count the committed prefix only.
    committed: str | None = None


def fixtures():
    x = SECRET
    end = x + CLOSE
    a = ANSWER
    good = call(a)
    decoy = call("R_FAKE_TOOL")
    off = {"chat_template_kwargs": {"enable_thinking": False}}
    on = {"chat_template_kwargs": {"enable_thinking": True}}
    tools = {**on, "tools": TOOLS}
    serial = {**tools, "parallel_tool_calls": False}
    rawtools = {**off, "tools": TOOLS}
    # Nested markers must not resume content or activate tools until the
    # outermost close. Leading duplicate opening tags are tested separately.
    for split in (False, True):
        mode = "char" if split else "token"
        yield Fixture("nested.implicit." + mode, "A" + OPEN + "B" + CLOSE + x + CLOSE + a, "AB" + x, a, char=split)
        yield Fixture(
            "nested.explicit." + mode,
            OPEN + "A" + OPEN + "B" + CLOSE + x + CLOSE + a,
            "AB" + x,
            a,
            char=split,
            options=off,
        )
        yield Fixture(
            "nested.truncated." + mode,
            "A" + OPEN + "B" + CLOSE + x,
            "AB" + x,
            "",
            char=split,
            truncate=True,
            reason="length",
        )
        yield Fixture(
            "nested.tool." + mode,
            "A" + OPEN + "B" + CLOSE + decoy + x + CLOSE + good,
            "AB" + decoy + x,
            "",
            (a,),
            "tool_calls",
            char=split,
            options=tools,
        )
        yield Fixture(
            "nested.serial." + mode,
            "A" + OPEN + "B" + CLOSE + decoy + x + CLOSE + good,
            "AB" + decoy + x,
            "",
            (a,),
            "tool_calls",
            char=split,
            options=serial,
            committed="A" + OPEN + "B" + CLOSE + decoy + x + CLOSE + good,
        )
        yield Fixture("orphan.close." + mode, CLOSE + a, "", a, options=off, char=split)
        yield Fixture("orphan.repeated." + mode, x + CLOSE + CLOSE + a, x, a, char=split)
        yield Fixture("orphan.tool." + mode, CLOSE + good, "", "", (a,), "tool_calls", options=rawtools, char=split)
        yield Fixture(
            "reason.literal." + mode, "x`" + CLOSE + "`" + x + CLOSE + a, "x`" + CLOSE + "`" + x, a, char=split
        )
        yield Fixture(
            "reason.fenced." + mode,
            "x\n```\n" + CLOSE + "\n```\n" + x + CLOSE + a,
            "x\n```\n" + CLOSE + "\n```\n" + x,
            a,
            char=split,
        )
    yield Fixture("implicit.default", end + a, x, a)
    yield Fixture(
        "implicit.effort",
        end + "\n\n" + a,
        x,
        a,
        options={"chat_template_kwargs": {"reasoning_effort": "low"}},
    )
    yield Fixture("implicit.empty", CLOSE + a, "", a)
    yield Fixture("implicit.blank", " \n" + CLOSE + "\n\n" + a, "", a)
    yield Fixture("implicit.zero_answer", end, x, "")
    yield Fixture("explicit.disabled_thinking", OPEN + end + a, x, a, options=off)
    yield Fixture("explicit.default", OPEN + end + a, x, a)
    yield Fixture("explicit.repeated_open", OPEN + end + a, x, a, options=on, char=True)
    yield Fixture("explicit.empty", OPEN + CLOSE + a, "", a, options=off)
    yield Fixture("plain", a, "", a, options=off)
    yield Fixture("plain.unicode", "🙂é中𠮷�", "", "🙂é中𠮷�", options=off, char=True)
    yield Fixture("plain.literal_suffix", a + "<thi", "", a + "<thi", options=off, char=True)
    yield Fixture("plain.disabled_prompt", a, "", a, options={"add_generation_prompt": False})
    yield Fixture(
        "plain.explicit_prompt",
        OPEN + end + a,
        x,
        a,
        options={"add_generation_prompt": False},
    )
    yield Fixture("unicode", x + "🧪𠮷�" + CLOSE + "北京🌏é", x + "🧪𠮷�", "北京🌏é", char=True)
    yield Fixture(
        "whitespace",
        x + "\n abc\ndef  \n" + CLOSE + "\n" + a + "\nsecond",
        x + "\n abc\ndef",
        a + "\nsecond",
        char=True,
    )
    yield Fixture(
        "hidden.special_skip",
        x + "<|im_start|>" + CLOSE + a + "<|im_start|>ok",
        x,
        a + "ok",
    )
    yield Fixture(
        "hidden.special_keep",
        x + "<|im_start|>" + CLOSE + a + "<|im_start|>ok",
        x + "<|im_start|>",
        a + "<|im_start|>ok",
        options={"skip_special_tokens": False},
    )
    yield Fixture("empty.unclosed", x, x, "")
    yield Fixture("hidden.truncated", x, x, "", reason="length", truncate=True)
    yield Fixture("before.answer", end, x, "", reason="length", truncate=True)
    yield Fixture("after.answer", end + a, x, a, reason="length", truncate=True)
    yield Fixture(
        "stop.reason",
        x + "CUT" + CLOSE + a,
        x,
        "",
        options={"stop": "CUT"},
        char=True,
        committed=x + "CUT",
    )
    yield Fixture(
        "stop.answer",
        end + a + "CUTlater",
        x,
        a,
        options={"stop": "CUT"},
        char=True,
        committed=end + a + "CUT",
    )
    yield Fixture("stop.tag", end + a, x, "", options={"stop": CLOSE}, char=True, committed=end)
    for j in range(1, len(CLOSE)):
        yield Fixture(
            f"partial.close{j}",
            x + CLOSE[:j],
            x,
            "",
            char=True,
            truncate=True,
            reason="length",
            partial=True,
        )
    # Character tokenization prevents accidental success from dedicated tag IDs.
    for i in range(7):
        yield Fixture(
            f"split.{i}",
            OPEN + "Z" * i + end + a,
            "Z" * i + x,
            a,
            options=off,
            char=True,
        )
    for tag, fence in [
        ("inline", "`"),
        ("fenced", "```"),
        ("tilde", "~~~"),
        ("four", "````"),
    ]:
        doc = "literal\n" + fence + ("\n" if len(fence) > 1 else "") + OPEN + "published" + CLOSE + "\n" + fence
        yield Fixture(f"literal.{tag}", doc, "", doc, options=off, char=True)
        yield Fixture(
            f"literal.tool.{tag}",
            doc + "\n" + good,
            "",
            doc,
            (a,),
            "tool_calls",
            options=rawtools,
            char=True,
        )
    yield Fixture("tool.template_default", good, "", "", (a,), "tool_calls", options=rawtools)
    yield Fixture("tool.explicit", OPEN + end + good, x, "", (a,), "tool_calls", options=rawtools)
    yield Fixture("tool.answer", end + a, x, a, options=tools)
    yield Fixture("tool.auto", end + good, x, "", (a,), "tool_calls", options=tools)
    yield Fixture(
        "tool.auto.char",
        end + good,
        x,
        "",
        (a,),
        "tool_calls",
        options=tools,
        char=True,
    )
    yield Fixture(
        "tool.parallel",
        end + good + "\n" + call("B"),
        x,
        "",
        (a, "B"),
        "tool_calls",
        options=tools,
    )
    yield Fixture(
        "tool.serial",
        end + good + call("B"),
        x,
        "",
        (a,),
        "tool_calls",
        options=serial,
        committed=end + good,
    )
    yield Fixture("tool.decoy", x + decoy + CLOSE + a, x + decoy, a, options=tools)
    yield Fixture(
        "tool.decoy_then_call",
        x + decoy + CLOSE + good,
        x + decoy,
        "",
        (a,),
        "tool_calls",
        options=serial,
        committed=x + decoy + CLOSE + good,
    )
    yield Fixture(
        "tool.decoy_then_pair",
        x + decoy + CLOSE + good + call("B"),
        x + decoy,
        "",
        (a, "B"),
        "tool_calls",
        options=tools,
        char=True,
    )
    yield Fixture("tool.none", end + a, x, a, options={**tools, "tool_choice": "none"})
    yield Fixture(
        "tool.require",
        end + good,
        x,
        "",
        (a,),
        "tool_calls",
        options={**tools, "tool_choice": "required"},
    )
    yield Fixture(
        "tool.name",
        end + good,
        x,
        "",
        (a,),
        "tool_calls",
        options={
            **tools,
            "tool_choice": {"type": "function", "function": {"name": "echo"}},
        },
    )
    yield Fixture(
        "tool.payload_tag",
        end + call(OPEN + "public" + CLOSE),
        x,
        "",
        (OPEN + "public" + CLOSE,),
        "tool_calls",
        options=tools,
    )
    yield Fixture(
        "tool.json_payload",
        end + '<tool_call>{"name":"echo","arguments":{"s":"<think>A</think>"}}</tool_call>',
        x,
        "",
        ("<think>A</think>",),
        "tool_calls",
        options=tools,
    )
    yield Fixture(
        "tool.think_truncated",
        x + decoy,
        x + decoy,
        "",
        reason="length",
        truncate=True,
        options=serial,
    )
    yield Fixture(
        "tool.call_truncated",
        end + good[:-8],
        x,
        "",
        reason="length",
        truncate=True,
        options=tools,
    )
    yield Fixture(
        "tool.invalid",
        end + good.replace("function=echo", "function=unknown"),
        x,
        "",
        reason="error",
        options=tools,
    )
    yield Fixture(
        "tool.partial.close",
        x + "</thi",
        x,
        "",
        char=True,
        truncate=True,
        reason="length",
        partial=True,
        options=tools,
    )
    yield Fixture(
        "tool.special",
        end + good,
        x,
        "",
        (a,),
        "tool_calls",
        options={**tools, "skip_special_tokens": False},
    )
    yield Fixture(
        "tool.text_before",
        end + a + "\n" + good,
        x,
        a,
        (a,),
        "tool_calls",
        options=tools,
    )
    yield Fixture(
        "tool.stop_hidden",
        x + "CUT" + CLOSE + good,
        x,
        "",
        options={**tools, "stop": "CUT"},
        char=True,
        committed=x + "CUT",
    )
    for i in range(7):
        yield Fixture(
            f"tool.offset{i}",
            "x" * i + x + CLOSE + good,
            "x" * i + x,
            "",
            (a,),
            "tool_calls",
            options=tools,
            char=True,
        )


def record(name, ok, **info):
    COUNTS[name.split(".")[0]] += 1
    if not ok:
        FAILED[name] += 1
    print(json.dumps(dict(id=name, ok=bool(ok), **info), ensure_ascii=False))


def require(ok, what):
    if not ok:
        raise ValueError(what)


class Replay:
    revision = "reasoning-synthetic"

    def __init__(self):
        self.data = {}
        self.block = threading.Event()
        self.block.set()
        self.widths = Counter()
        self.peak = 0
        self.cross = 0

    def run(self, step):
        if not self.block.wait(timeout=5):
            raise RuntimeError("client admission timeout")
        values = []
        self.peak = max(self.peak, len(step.rows))
        for r, span in zip(step.rows, step.lengths(), strict=True):
            pos = len(r.out)
            toks = self.data.get(r.cache_salt, [EOT])[pos : pos + (1 if step.prefill else span)]
            if not step.prefill:
                self.widths[len(toks)] += 1
                if 248069 in toks and 248058 in toks:
                    self.cross += 1
            values.append(toks)
        return values, None


def parse_wire(raw, stream, status):
    if stream:
        lines = [line[6:] for line in raw.splitlines() if line.startswith("data: ")]
        require(
            lines and lines[-1] == "[DONE]" and lines.count("[DONE]") == 1,
            "SSE completion marker",
        )
        parts = list(map(json.loads, lines[:-1]))
        require(status == 200 and len(set(x["id"] for x in parts)) == 1, "SSE envelope")
        choices = [c for p in parts for c in p["choices"]]
        finishes = [c["finish_reason"] for c in choices if c.get("finish_reason")]
        require(
            len(finishes) == 1 and choices[-1]["finish_reason"] == finishes[0],
            "SSE terminal reason",
        )
        if finishes[0] == "error":
            require(len([p for p in parts if p.get("error")]) == 1, "SSE error")
            return "error", [c["delta"] for c in choices], None, []
        require(
            sum(p.get("usage") is not None for p in parts) == 1 and not parts[-1]["choices"],
            "SSE usage",
        )
        require(not any(p.get("error") for p in parts), "SSE unexpected error")
        messages = [c["delta"] for c in choices]
        usage = parts[-1]["usage"]
        groups = {}
        for m in messages:
            for d in m.get("tool_calls") or []:
                idx = d["index"]
                require(type(idx) is int and 0 <= idx <= len(groups), "tool index")
                c = groups.setdefault(idx, dict(id="", name="", args=""))
                c["id"] += d.get("id") or ""
                fn = d.get("function") or {}
                c["name"] += fn.get("name") or ""
                c["args"] += fn.get("arguments") or ""
        return finishes[0], messages, usage, list(groups.values())
    data = json.loads(raw)
    if status == 502:
        require(data.get("error"), "JSON error")
        return "error", [], None, []
    require(status == 200, "status_" + str(status))
    c = data["choices"][0]
    msg = c["message"]
    calls = [
        dict(id=v["id"], name=v["function"]["name"], args=v["function"]["arguments"])
        for v in msg.get("tool_calls") or []
    ]
    return c["finish_reason"], [msg], data["usage"], calls


def compare(c, stream, result, hidden, raw_mode, need):
    end, messages, usage, calls = result
    require(end == c.reason, "wrong finish")
    for m in messages:
        if hidden or raw_mode:
            require(not any(t in m for t in TAGS), "hidden or legacy reasoning field")
        else:
            require((m.get(TAGS[0]) or "") == (m.get(TAGS[1]) or ""), "alias mismatch")
    a = "".join(m.get("content") or "" for m in messages)
    r = "".join(m.get("reasoning") or "" for m in messages)
    if not raw_mode:
        require(SECRET not in a and "R_FAKE_TOOL" not in a, "reasoning in content")
    if end == "error":
        return {}
    require(
        usage["prompt_tokens"] + usage["completion_tokens"] == usage["total_tokens"],
        "usage sum",
    )
    require(usage["completion_tokens"] == need, "usage accepted count")
    if not c.options.get("skip_special_tokens", True):
        a = a.removesuffix("<|im_end|>")
        r = r.removesuffix("<|im_end|>")
    require(a.strip() == c.answer.strip(), "answer mismatch")
    if not (hidden or raw_mode):
        require(
            (r.strip().startswith(c.think.strip()) if c.partial else r.strip() == c.think.strip()),
            "reasoning mismatch",
        )
    if end == "tool_calls":
        require(len(calls) == len(c.values), "missing or extra calls")
        for entry, val in zip(calls, c.values, strict=True):
            require(entry["id"] and entry["id"] not in SEEN, "nonunique tool id")
            SEEN.add(entry["id"])
            require(
                entry["name"] == "echo" and json.loads(entry["args"]) == {"s": val},
                "arguments mismatch",
            )
    elif end != "length" or not stream:
        require(not calls, "unexpected call")
    return dict(events=len(messages), tokens=need, calls=len(calls))


def ids(front, c, text):
    if c.char:
        return [v for ch in text for v in front.tokens.encode(ch, add_special_tokens=False).ids]
    return front.tokens.encode(text, add_special_tokens=False).ids


async def probe(client, front, backend, c, width, stream, mode, ident):
    hidden = "hide" in mode
    legacy = "legacy" in mode
    switches = {
        "show": dict(enable_reasoning_parser=True),
        "hide": dict(enable_reasoning_parser=True, include_reasoning=False),
        "legacy": {},
        "implicit_show": dict(include_reasoning=True),
        "implicit_hide": dict(include_reasoning=False),
        "legacy_explicit": dict(enable_reasoning_parser=False, include_reasoning=True),
        "hide_explicit": dict(enable_reasoning_parser=False, include_reasoning=False),
    }[mode]
    tokens = ids(front, c, c.text) + ([] if c.truncate else [EOT])
    backend.data[ident] = tokens
    expected = len(ids(front, c, c.committed)) if c.committed is not None else len(tokens)
    body = dict(
        messages=[QUERY],
        stream=stream,
        max_tokens=len(tokens),
        cache_salt=ident,
        **c.options,
        **switches,
    )
    if stream:
        body["stream_options"] = {"include_usage": True}
    info = dict(width=width, stream=stream, mode=mode)
    try:
        async with client.post(CHAT, json=body) as response:
            wire = await response.text()
            if hidden:
                require(
                    SECRET not in wire and "R_FAKE_TOOL" not in wire,
                    "hidden raw marker",
                )
            result = parse_wire(wire, stream, response.status)
            info.update(compare(c, stream, result, hidden, legacy, expected))
            record(c.name, True, **info)
    except Exception as exc:
        # Only report the invariant. Never include untrusted response data.
        label = str(exc) if type(exc) is ValueError else type(exc).__name__
        record(c.name, False, error=label[:110], **info)


async def option_checks(client, front):
    sample = [
        QUERY,
        {"role": "assistant", "reasoning": SECRET, "content": "OK"},
        {"role": "user", "content": "Again"},
    ]

    async def tokenize(turn):
        history = [sample[0], turn, sample[2]]
        async with client.post("/tokenize", json=dict(messages=history, enable_reasoning_parser=True)) as response:
            data = await response.json()
            return data.get("tokens", []), response.status

    aliases = []
    for keys in (TAGS, TAGS[:1], TAGS[1:]):
        turn = dict(role="assistant", content="OK", **{k: SECRET for k in keys})
        tokens, status = await tokenize(turn)
        history = front.tokens.decode(tokens, skip_special_tokens=False)
        aliases.append(tokens)
        record(
            "request.history_alias",
            status == 200 and history.count(SECRET) == 1,
            status=status,
            fields=list(keys),
        )
    record("request.history_equal", all(aliases) and aliases[0] == aliases[1] == aliases[2])
    for field in ("include_reasoning", "enable_reasoning_parser"):
        for invalid in ("false", 0, 1, None, [], {}):
            body = dict(messages=[QUERY], **{field: invalid})
            r = await client.post(CHAT, json=body)
            await r.read()
            record(
                "request.bad_type",
                r.status == 400,
                field=field,
                kind=type(invalid).__name__,
                status=r.status,
            )
        r = await client.post("/v1/completions", json=dict(prompt="hello", **{field: True}))
        await r.read()
        record("request.completions", r.status == 400, field=field, status=r.status)
    for key, opts in (
        (
            "history_conflict",
            dict(
                messages=[
                    QUERY,
                    dict(
                        role="assistant",
                        content="X",
                        reasoning="x",
                        reasoning_content="y",
                    ),
                    sample[2],
                ]
            ),
        ),
        (
            "hidden_lp",
            dict(messages=[QUERY], include_reasoning=False, logprobs=True, max_tokens=1),
        ),
    ):
        r = await client.post(CHAT, json=dict(enable_reasoning_parser=True, **opts))
        await r.read()
        record("request." + key, r.status == 400, status=r.status)


async def mixed(client, service, front, backend):
    # Force multiple in-flight requests exposing both active and hidden channels,
    # with and without tools. Interleave two policies in each decode batch.
    backend.block.clear()
    backend.peak = 0
    jobs = []
    for i in range(24):
        opening = SECRET + str(i) + " " * 2 + "alpha " * 41
        answer = f"DONE #{i} 🚟"
        think = {"chat_template_kwargs": {"enable_thinking": True}}
        if i % 3 == 0:
            c = Fixture("mixed.text", opening + CLOSE + answer, opening, answer, options=think)
        elif i % 3 == 1:
            c = Fixture(
                "mixed.tool",
                opening + CLOSE + call(answer),
                opening,
                "",
                (answer,),
                "tool_calls",
                options=dict(think, tools=TOOLS),
            )
        else:
            malformed = opening + CLOSE + call(answer).replace("function=echo", "function=unknown")
            c = Fixture(
                "mixed.bad",
                malformed,
                opening,
                "",
                reason="error",
                options=dict(think, tools=TOOLS),
            )
        task = probe(
            client,
            front,
            backend,
            c,
            7,
            i % 2 == 0,
            "hide" if i % 4 < 2 else "show",
            f"mix-{i}",
        )
        jobs.append(asyncio.create_task(task))
    try:
        for _ in range(500):
            if len(service.queue.active) + len(service.queue.pending) == 24:
                break
            await asyncio.sleep(0.004)
    finally:
        backend.block.set()
    await asyncio.gather(*jobs)
    record("mixed.concurrent", backend.peak >= 4, max_rows=backend.peak)


async def run_width(front, width):
    # These recorded spans start inside an open thought unless the fixture opts out.
    opts = SimpleNamespace(pages=1025, width=width, chunk=4096, enable_thinking=True)
    backend = Replay()
    service = Service(opts, backend, front)

    # No speculative drafts are synthesized. Fix only the in-memory span cap
    # to exercise the wire parser on already verified 1-, 7- and 32-ID groups.
    def select(remaining, accepted, due):
        if accepted and (due or not remaining):
            return "decode", width
        return "prefill", remaining

    # Preserve the production policy signature and all Queue.commit checks.
    service.queue.select = lambda remaining, accepted, due, *_: select(remaining, accepted, due)
    client = TestClient(TestServer(service.app()))
    await client.start_server()
    task = asyncio.create_task(service.drive())
    try:
        pool = list(fixtures())
        for index, c in enumerate(pool):
            for vis in ("show", "hide"):
                for stream in (False, True):
                    await probe(
                        client,
                        front,
                        backend,
                        c,
                        width,
                        stream,
                        vis,
                        f"q-{width}-{index}-{stream}-{vis}",
                    )
        for mode in (
            "legacy",
            "legacy_explicit",
            "implicit_show",
            "implicit_hide",
            "hide_explicit",
        ):
            legacy = "legacy" in mode
            x = SECRET + CLOSE + ANSWER
            c = Fixture("defaults." + mode, x, "" if legacy else SECRET, x if legacy else ANSWER)
            for stream in (False, True):
                await probe(
                    client,
                    front,
                    backend,
                    c,
                    width,
                    stream,
                    mode,
                    f"extras-{width}-{stream}-{mode}",
                )
        if width == 7:
            await mixed(client, service, front, backend)
        if width == 32:
            await option_checks(client, front)
        ready = (await client.get("/health")).status == 200
        ok = (
            width in backend.widths
            and (width == 1 or backend.cross > 0)
            and ready
            and not task.done()
            and not service.queue.active
            and not service.queue.pending
            and not service.inflight
            and len(service.queue.free) == 1025
        )
        record(
            "batch.drained",
            ok,
            width=width,
            largest=max(backend.widths, default=0),
            combined_tags=backend.cross,
            free=len(service.queue.free),
        )
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await client.close()


async def main():
    front = Frontend(Path(os.getenv("MODEL_DIR", "/model")))
    for width in (1, 7, 32):
        await run_width(front, width)
    print(
        json.dumps(
            dict(
                summary=True,
                total=sum(COUNTS.values()),
                failed=sum(FAILED.values()),
                failures=FAILED,
                groups=COUNTS,
                call_ids=len(SEEN),
            )
        )
    )
    return int(bool(FAILED))


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
