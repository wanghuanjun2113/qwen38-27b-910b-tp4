"""Run on the host against an isolated instance. Resets the prefix cache."""

import json
import os
from urllib.error import HTTPError
from urllib.request import Request, urlopen

BASE = "http://127.0.0.1:" + os.getenv("PORT", "19094")
CHAT = "/v1/chat/completions"


def request(path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    return urlopen(
        Request(BASE + path, data, {"Content-Type": "application/json"}), timeout=180
    )


def call(path, body=None):
    with request(path, body) as response:
        return json.load(response)


health = call("/health")
assert health["ready"] and call("/live")["alive"]
assert health["model"] == "qwen3.6"
assert call("/v1/models")["data"][0]["max_model_len"] == 131072
body = {
    "model": "qwen3.6",
    "temperature": 0,
    "max_tokens": 16,
    "messages": [
        {"role": "user", "content": "Compute 2+2. Reply with only the number."}
    ],
    "chat_template_kwargs": {"enable_thinking": False},
}
reply = call(CHAT, body)
assert reply["choices"][0]["message"]["content"].strip() == "4"
tokens = call("/tokenize", body)["tokens"]
assert len(tokens) == reply["usage"]["prompt_tokens"]
for prompt in (tokens, "The first three prime numbers are"):
    value = call(
        "/v1/completions",
        {"prompt": prompt, "max_tokens": 1, "logprobs": True, "top_logprobs": 3},
    )
    assert len(value["choices"][0]["logprobs"]["content"][0]["top_logprobs"]) == 3
with request(
    CHAT, dict(body, stream=True, stream_options={"include_usage": True})
) as res:
    events = [line[6:].strip() for line in res if line.startswith(b"data: ")]
assert events[-1] == b"[DONE]"
chunks = list(map(json.loads, events[:-1]))
assert (
    "".join(x["delta"].get("content", "") for r in chunks for x in r["choices"]).strip()
    == "4"
)
assert chunks[-1]["usage"]["completion_tokens"] == reply["usage"]["completion_tokens"]
assert call("/reset_prefix_cache", {}) == {"ok": True}
long = dict(
    body,
    messages=[
        {"role": "user", "content": ("One. Two. Three. " * 80) + "Reply with 4."}
    ],
)
a, b, c = [
    call(CHAT, dict(long, cache_salt=v)) for v in ("example", "example", "separate")
]
hits = [v["usage"]["prompt_tokens_details"]["cached_tokens"] for v in (a, b, c)]
if os.getenv("C17_SINGLE_TENANT") == "1":
    assert hits[0] == hits[2] == 0 and hits[1] > 0
else:
    assert hits == [0, 0, 0]
assert a["choices"] == b["choices"] == c["choices"]
with request("/metrics") as res:
    assert b"prefix_cache_hits_total" in res.read()
sample = dict(
    body,
    temperature=0.8,
    seed=324,
    max_tokens=32,
    messages=[{"role": "user", "content": "Tell a short story about ice."}],
)
first = call(CHAT, dict(sample, top_k=40, top_p=0.95))
again = call(CHAT, dict(sample, topK=40, topP=0.95))
assert first["choices"] == again["choices"]
assert first["usage"]["completion_tokens"] > 1
assert call(CHAT, dict(body, temperature=1.2, top_k=1))["choices"] == reply["choices"]
for invalid in (
    {"skip_special_tokens": "false"},
    {"stream": True, "stream_options": "bad"},
    {"logprobs": True, "top_logprobs": 1.5, "max_tokens": 1},
    {"top_k": 64, "topK": 64},
    {"logit_bias": {"17": 20}},
    {"temperature": -0.7},
    {"top_p": 0},
    {"top_k": 248078},
    {"seed": 1.2},
    {"n": 2},
    {"cache_salt": ""},
    {"logprobs": True},
):
    try:
        call(CHAT, dict(body, **invalid))
    except HTTPError as e:
        assert e.code == 400
    else:
        raise AssertionError(invalid)
print(
    json.dumps(
        {
            "revision": health["revision"],
            "policy": health["policy"],
            "routes": 8,
            "answer": reply["choices"][0]["message"]["content"].strip(),
            "sse_done": True,
            "cache_hits": hits,
            "rejected": 12,
            "seed_repeat": True,
        }
    )
)
