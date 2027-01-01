"""Public HTTP contract and mixed-mode burst. Run only on a dedicated service."""

import argparse
import asyncio
import json

import aiohttp

if __package__:
    from .endpoints import endpoint
else:
    from endpoints import endpoint


async def check(port):
    base = f"http://127.0.0.1:{port}"
    chat = "/v1/chat/completions"
    text = "/v1/completions"
    messages = [
        {"role": "user", "content": "Calculate 17 + 25. Reply only with the result."}
    ]
    template = {"messages": messages, "max_completion_tokens": 48}
    plain = {"prompt": "17+25=", "max_tokens": 48}
    summary = {"invalid": 0, "tokenize": 0, "text": 0, "mixed": 0}

    async with aiohttp.ClientSession() as client:

        async def post(path, body):
            async with client.post(base + endpoint(path), json=body) as res:
                assert res.status == 200
                return await res.json()

        async def invalid(path, body):
            async with client.post(base + endpoint(path), json=body) as res:
                assert res.status == 400
                assert (await res.json())["error"]["type"] == "invalid_request_error"
                summary["invalid"] += 1

        for path, body in ((text, plain), (chat, template)):
            for field in ("presence_penalty", "frequency_penalty"):
                for bad in (-2.001, 2.1, False, "1", None, []):
                    await invalid(path, {**body, field: bad})
            for fmt in (
                [],
                {"type": "json"},
                {"type": "json_schema"},
                {
                    "type": "json_schema",
                    "json_schema": {"name": "bad name", "schema": {}},
                },
                {
                    "type": "json_schema",
                    "json_schema": {"name": "valid", "strict": 1, "schema": {}},
                },
            ):
                await invalid(path, {**body, "response_format": fmt})
            for schema in (
                {"type": "bad"},
                {"$ref": "file:///should-not-resolve"},
                {"$ref": "#/$defs/no_such_def"},
                {"type": "integer", "minimum": 3, "maximum": 2},
                {"type": "array", "uniqueItems": True},
            ):
                await invalid(path, {**body, "structured_outputs": {"json": schema}})
            spec = {"structured_outputs": {"json": {"type": "object"}}}
            for other in (
                {"ignore_eos": True},
                {"stop": "quit"},
                {"skip_special_tokens": False},
                {"response_format": {"type": "json_object"}},
                {"logprobs": True, "max_completion_tokens": 1},
            ):
                await invalid(path, {**body, **spec, **other})
        await invalid(
            chat,
            {
                **template,
                "tools": [{"type": "function", "function": {"name": "test"}}],
                "response_format": {"type": "json_object"},
            },
        )
        for value in (-2, True, "10", 1.1, []):
            await invalid(chat, {**template, "thinking_token_budget": value})
        for value in ([], False, "unsupported"):
            await invalid(chat, {**template, "reasoning_effort": value})
        for value in (0, -1, "7", False):
            await invalid(chat, {**template, "max_completion_tokens": value})
        for effort, mode in (
            ("none", None),
            ("minimal", "low"),
            ("low", "low"),
            ("medium", "medium"),
            ("high", "xhigh"),
            ("xhigh", "xhigh"),
            ("max", "xhigh"),
        ):
            opts = (
                {"enable_thinking": False}
                if mode is None
                else {"reasoning_effort": mode}
            )
            a = await post("/tokenize", {**template, "reasoning_effort": effort})
            b = await post("/tokenize", {**template, "chat_template_kwargs": opts})
            assert a["tokens"] == b["tokens"]
            summary["tokenize"] += 1

        # The legacy completions endpoint uses .text instead of .delta.
        for stream in (False, True):
            for use_format in (False, True):
                want = {"data": "\u96ea </think> <tool_call> \n", "id": 42}
                schema = {"const": want}
                fmt = {
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {"name": "test", "schema": schema},
                    }
                }
                if not use_format:
                    fmt = {"structured_outputs": {"json": schema}}
                data = {
                    **plain,
                    **fmt,
                    "stream": stream,
                    "presence_penalty": 0.7,
                    "frequency_penalty": -1,
                }
                if not stream:
                    result = await post(text, data)
                    choice = result["choices"][0]
                    assert (
                        choice["finish_reason"] == "stop"
                        and json.loads(choice["text"]) == want
                    )
                else:
                    data["stream_options"] = {"include_usage": True}
                    chunks = []
                    endings = []
                    marker = 0
                    usage = 0
                    async with client.post(base + endpoint(text), json=data) as r:
                        assert r.status == 200
                        async for line in r.content:
                            if not line.strip():
                                continue
                            assert line.startswith(b"data: ") and not marker
                            if line.strip() == b"data: [DONE]":
                                marker += 1
                                continue
                            value = json.loads(line[6:])
                            assert "error" not in value
                            if value["choices"]:
                                choice = value["choices"][0]
                                assert not endings
                                chunks.append(choice["text"])
                                if choice["finish_reason"]:
                                    endings.append(choice["finish_reason"])
                            else:
                                assert (
                                    endings and value["usage"]["completion_tokens"] > 0
                                )
                                usage += 1
                    assert (
                        marker == usage == 1
                        and endings == ["stop"]
                        and json.loads("".join(chunks)) == want
                    )
                summary["text"] += 1

        async def mixed(i):
            b = {
                **template,
                "cache_salt": "controls-burst",
                "max_completion_tokens": 96,
            }
            if i % 4 == 0:
                b.update(reasoning_effort="none")
            elif i % 4 == 1:
                b.update(
                    reasoning_effort="low",
                    thinking_token_budget=i % 11,
                    include_reasoning=False,
                )
            elif i % 4 == 2:
                b.update(
                    presence_penalty=0.125,
                    frequency_penalty=-0.25,
                    structured_outputs={
                        "json": {"const": {"index": i, "text": "<think>"}}
                    },
                )
            else:
                b.update(
                    temperature=0.8,
                    top_k=32,
                    top_p=0.85,
                    seed=i,
                    presence_penalty=1.0,
                    frequency_penalty=0.5,
                    reasoning_effort="low",
                    include_reasoning=False,
                    thinking_token_budget=i % 9,
                    structured_outputs={"json": {"const": [i, False]}},
                )
            r = await post(chat, b)
            choice = r["choices"][0]
            msg = choice["message"]
            assert choice["finish_reason"] == "stop"
            assert "reasoning" not in msg and "reasoning_content" not in msg
            if i % 4 < 2:
                assert msg["content"].strip() == "42"
            elif i % 4 == 2:
                assert json.loads(msg["content"]) == {"index": i, "text": "<think>"}
            else:
                assert json.loads(msg["content"]) == [i, False]
            if "thinking_token_budget" in b:
                assert (
                    r["usage"]["completion_tokens_details"]["reasoning_tokens"]
                    <= b["thinking_token_budget"]
                )
            summary["mixed"] += 1

        for seq in (range(32), reversed(range(32))):
            await asyncio.gather(*(mixed(i) for i in seq))
        async with client.get(base + endpoint("/health")) as response:
            assert response.status == 200
        print(json.dumps(dict(summary, ok=True)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", type=int, default=19094)
    asyncio.run(check(p.parse_args().port))
