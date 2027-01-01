"""Check a running QwenInfer service. Prints counts only, never reasoning text."""

import argparse
import http.client
import json
from concurrent.futures import ThreadPoolExecutor

if __package__:
    from .endpoints import endpoint
else:
    from endpoints import endpoint

CHAT = "/v1/chat/completions"
MESSAGES = [
    {"role": "user", "content": "Calculate 17 + 25. Reply with only the number."}
]


def post(port, path, body, status=200):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    try:
        conn.request(
            "POST", endpoint(path), json.dumps(body), {"Content-Type": "application/json"}
        )
        response = conn.getresponse()
        payload = response.read()
        assert response.status == status, (path, response.status)
        if path == CHAT and body.get("stream") and status == 200:
            frames = [
                line[6:] for line in payload.splitlines() if line.startswith(b"data: ")
            ]
            assert frames[-1] == b"[DONE]" and frames.count(b"[DONE]") == 1
            return [json.loads(f) for f in frames[:-1]]
        return [json.loads(payload)]
    finally:
        conn.close()


def check(port, default):
    off = {"chat_template_kwargs": {"enable_thinking": False}}
    on = {"chat_template_kwargs": {"enable_thinking": True}}
    cases = [
        ({}, default),
        (off, False),
        (on, True),
        ({"enable_thinking": False}, False),
        ({"enable_thinking": True}, True),
        ({"enable_thinking": True, "reasoning_effort": "none", **off}, True),
        ({"enable_thinking": False, "reasoning_effort": "high", **on}, False),
        ({"reasoning_effort": "none"}, False),
        ({"reasoning_effort": "low"}, True),
        ({"include_reasoning": False}, default),
    ]
    kinds = (
        {},
        {"response_format": {"type": "json_object"}},
        {
            "tools": [
                {
                    "type": "function",
                    "function": {"name": "add", "parameters": {"type": "object"}},
                }
            ],
            "tool_choice": "required",
        },
    )
    for kind in kinds:

        def tokens(options):
            return post(port, "/tokenize", {"messages": MESSAGES, **kind, **options})[
                0
            ]["tokens"]

        enabled, disabled = tokens(on), tokens(off)
        assert enabled != disabled
        for options in (
            {},
            {"thinking_token_budget": 16},
            {"enable_reasoning_parser": True},
            {"include_reasoning": True},
        ):
            assert tokens(options) == (enabled if default else disabled)
        assert tokens({"reasoning_effort": "none"}) == disabled
        assert (
            tokens({"enable_thinking": False, "reasoning_effort": "high", **on})
            == disabled
        )
        assert (
            tokens({"enable_thinking": True, "reasoning_effort": "none", **off})
            == enabled
        )
        assert tokens({"enable_thinking": False, "extension_probe": 1}) == disabled
        for level in ("low", "medium", "xhigh"):
            assert tokens({"reasoning_effort": level}) == tokens(
                {
                    "chat_template_kwargs": {
                        "enable_thinking": True,
                        "reasoning_effort": level,
                    }
                }
            )
    for path in (CHAT, "/tokenize"):
        for options in (
            {"reasoning_effort": "none", **on},
            {"reasoning_effort": "high", **off},
            {"chat_template_kwargs": {"enable_thinking": "false"}},
            {"enable_thinking": "false"},
            {"enable_thinking": None},
            {"enable_thinking": False, "reasoning_effort": "invalid"},
        ):
            post(port, path, {"messages": MESSAGES, **options}, 400)

    def generate(case):
        (options, expected), stream, budget = case
        body = {
            "messages": MESSAGES,
            "temperature": 0,
            "max_completion_tokens": 256,
            "thinking_token_budget": budget,
            "include_reasoning": True,
            "stream": stream,
            **options,
        }
        if stream:
            body["stream_options"] = {"include_usage": True}
        prompt = post(port, "/tokenize", body)[0]["tokens"]
        content = []
        visible = False
        ends = []
        usage = None
        for event in post(port, CHAT, body):
            assert "error" not in event
            if event.get("usage"):
                usage = event["usage"]
            for choice in event["choices"]:
                if choice["finish_reason"]:
                    ends.append(choice["finish_reason"])
                msg = choice["delta" if stream else "message"]
                assert msg.get("reasoning") == msg.get("reasoning_content")
                visible |= bool(msg.get("reasoning"))
                content.append(msg.get("content") or "")
        assert ends == ["stop"] and usage["prompt_tokens"] == len(prompt)
        thought = usage["completion_tokens_details"]["reasoning_tokens"]
        assert 0 <= thought <= budget and bool(thought) == expected
        assert visible == (expected and body["include_reasoning"])
        answer = "".join(content).strip()
        if budget == 16 and expected:
            # A forced closure can interrupt the model mid-sentence. Check
            # the cap and final answer separately from natural completion.
            assert thought == 16 and answer.splitlines()[-1].strip() == "42"
        else:
            assert thought < budget and answer == "42"
        return thought, answer, usage["completion_tokens"]

    jobs = [
        (case, stream, budget)
        for budget in (128, 16)
        for case in cases
        for stream in (False, True)
    ]
    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(generate, jobs))
    assert results[::2] == results[1::2]
    counts = [r[0] for r in results]
    print(
        json.dumps(
            {
                "ok": True,
                "default_thinking": default,
                "mixed_requests": len(counts),
                "thinking_requests": sum(bool(n) for n in counts),
            }
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=19094)
    parser.add_argument("--expect-thinking", action="store_true")
    args = parser.parse_args()
    check(args.port, args.expect_thinking)
