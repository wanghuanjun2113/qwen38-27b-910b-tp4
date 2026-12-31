"""Only exercise a loopback QA instance with synthetic inputs."""

import json
import os
import time
from http.client import IncompleteRead
from urllib.request import Request, ProxyHandler, build_opener
from urllib.error import HTTPError

CHAT = "/v1/chat/completions"
COMP = "/v1/completions"
URL = "http://127.0.0.1:" + os.environ.get("PORT", "19094")


def output(code, expect, passed, **observed):
    print(
        json.dumps(
            {"id": code, "expected": expect, "ok": bool(passed), **observed},
            ensure_ascii=False,
        ),
        flush=True,
    )


def call(path, body=None, url=URL, timeout=45):
    req = Request(
        url + path,
        None if body is None else json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    try:
        f = build_opener(ProxyHandler({})).open(req, timeout=timeout)
    except HTTPError as e:
        f = e
    with f:
        status = f.status
        mime = f.headers.get_content_type()
        incomplete = None
        try:
            if mime == "text/event-stream":
                raw = []
                try:
                    for line in f:
                        if line.startswith(b"data: "):
                            raw.append(line[6:].strip())
                except (IncompleteRead, Exception) as exc:
                    incomplete = type(exc).__name__
                chunks = [json.loads(b) for b in raw if b != b"[DONE]"]
                choices = [c for part in chunks for c in part.get("choices", [])]
                text = "".join(
                    c.get("delta", {}).get("content", c.get("text", ""))
                    for c in choices
                )
                usage = next((p["usage"] for p in chunks if p.get("usage")), {})
                result = dict(
                    status=status,
                    sse=True,
                    text=text,
                    usage=usage,
                    finish=[
                        c.get("finish_reason")
                        for c in choices
                        if c.get("finish_reason")
                    ],
                    done=raw.count(b"[DONE]"),
                    done_last=bool(raw and raw[-1] == b"[DONE]"),
                    errors=[p["error"] for p in chunks if "error" in p],
                    events=len(chunks),
                    incomplete=incomplete,
                    usage_events=sum("usage" in p for p in chunks),
                )
                return result
            raw = f.read()
        except Exception as e:
            return dict(status=status, interrupted=type(e).__name__)
        if mime != "application/json":
            return dict(status=status, plain=raw.decode(errors="replace"))
        x = json.loads(raw)
        if "choices" not in x:
            return dict(status=status, body=x)
        c = x["choices"][0]
        return dict(
            status=status,
            sse=False,
            kind=x["object"],
            choices=len(x["choices"]),
            text=c.get("message", {}).get("content", c.get("text", "")),
            finish=[c["finish_reason"]],
            usage=x["usage"],
            lp=c.get("logprobs"),
        )


def tokens(n):
    return dict(prompt=[32], max_tokens=n, temperature=0)


def health(url=URL):
    return call("/health", url=url, timeout=3)


def stats(url=URL):
    raw = call("/metrics", url=url, timeout=15)["plain"]
    return {
        k: float(v)
        for k, v in (
            line.split()
            for line in raw.splitlines()
            if "{" not in line and line.startswith(("engine:", "vllm:"))
        )
    }


def chat(text, n=16, **kwargs):
    return dict(
        messages=[dict(role="user", content=text)],
        max_tokens=n,
        chat_template_kwargs=dict(enable_thinking=False),
        **kwargs,
    )


def cached(r):
    return r["usage"]["prompt_tokens_details"]["cached_tokens"]


def cases():
    valid = [
        ("text", dict(prompt="two plus two =")),
        ("token_ids", dict(prompt=[16, 17])),
        ("model", dict(model="qwen3.6")),
        ("lp", dict(logprobs=True, top_logprobs=3)),
        ("seed_min", dict(seed=-(1 << 63), temperature=1.0, top_k=64, top_p=0.95)),
        ("seed_max", dict(seed=(1 << 63) - 1, temperature=1.0, topK=65, topP=1)),
        ("p_tiny", dict(top_p=1e-20, temperature=0.01)),
        ("k_all", dict(top_k=248077, temperature=0.4)),
        ("max_precedence", dict(max_tokens=0, max_completion_tokens=1)),
    ]
    bad = [
        ("n", dict(n=2)),
        ("negative_t", dict(temperature=-0.01)),
        ("nan_t", dict(temperature=float("nan"))),
        ("infinite_t", dict(temperature=float("inf"))),
        ("bool_t", dict(temperature=False)),
        ("p0", dict(top_p=0)),
        ("p_gt1", dict(top_p=1.2)),
        ("k_big", dict(top_k=248078)),
        ("float_k", dict(top_k=0.5)),
        ("k_conflict", dict(top_k=4, topK=4)),
        ("p_conflict", dict(top_p=0.2, topP=0.8)),
        ("seed_oor", dict(seed=1 << 63)),
        ("seed_float", dict(seed=0.1)),
        ("max0", dict(max_tokens=0)),
        ("max_negative", dict(max_tokens=-1)),
        ("max_bool", dict(max_tokens=True)),
        ("max_oversize", dict(max_tokens=131072)),
        ("token_negative", dict(prompt=[-1])),
        ("token_padding", dict(prompt=[248077])),
        ("empty_prompt", dict(prompt=[])),
        ("bool_prompt", dict(prompt=[True])),
        ("empty_salt", dict(cache_salt="")),
        ("big_salt", dict(cache_salt="x" * 257)),
        ("salt_wrong_type", dict(cache_salt=True)),
        ("wrong_model", dict(model="not-served")),
        ("batch_strings", dict(prompt=["A", "B"])),
        ("batch_ids", dict(prompt=[[32], [33]])),
        ("lp_stream", dict(stream=True, logprobs=True)),
        ("lp_many", dict(logprobs=True, max_tokens=2)),
        ("lp_too_many", dict(logprobs=True, top_logprobs=21)),
        ("bad_stop", dict(stop=[None])),
    ]
    for tag, opts in valid:
        yield "A.ok." + tag, COMP, {**tokens(1), **opts}, "2xx"
    for tag, opts in bad:
        yield "A.bad." + tag, COMP, {**tokens(1), **opts}, "4xx"
    yield "A.bad.json_array", COMP, [tokens(1), tokens(1)], "4xx"
    yield "A.bad.messages_empty", CHAT, {"messages": [], "max_tokens": 1}, "4xx"
    for tag, opts in [
        ("n_bool", dict(n=True)),
        ("n_float", dict(n=1.0)),
        ("stream_string", dict(stream="false")),
        ("stream_options_type", dict(stream=True, stream_options="x")),
        ("stop_empty", dict(stop="")),
        ("stop_member", dict(stop=[""])),
        ("stop_false", dict(stop=False)),
        ("stop_zero", dict(stop=0)),
        ("ignore_eos_type", dict(ignore_eos="false")),
        ("skip_special_type", dict(skip_special_tokens="false")),
        ("lp_zero", dict(logprobs=True, top_logprobs=0)),
        ("lp_fractional", dict(logprobs=True, top_logprobs=1.5)),
        ("lp_bool", dict(logprobs=True, top_logprobs=True)),
        ("lp_stream_zero", dict(logprobs=True, top_logprobs=0, stream=True)),
    ]:
        yield "A.strict." + tag, COMP, {**tokens(1), **opts}, "4xx"
    opts = chat("Reply with the number 4.", 1)
    yield "A.strict.both", CHAT, dict(opts, prompt=[17, 18]), "4xx"
    yield "A.strict.chat_prompt", CHAT, tokens(1), "4xx"
    yield "A.strict.comp_messages", COMP, opts, "4xx"
    yield (
        "A.strict.missing_content",
        CHAT,
        dict(opts, messages=[{"role": "user"}]),
        "4xx",
    )
    yield (
        "A.strict.bad_role",
        CHAT,
        dict(opts, messages=[dict(role="stranger", content="Hi")]),
        "4xx",
    )
    yield "A.strict.media", CHAT, chat([dict(type="audio", audio={})], 1), "4xx"
    yield (
        "A.strict.image",
        CHAT,
        chat(
            [dict(type="image_url", image_url=dict(url="data:image/png;base64,YWJj"))],
            1,
        ),
        "4xx",
    )
    for tag, opts in [
        ("frequency_range", dict(frequency_penalty=2.01)),
        ("presence_range", dict(presence_penalty=-2.01)),
        ("json_type", dict(response_format={"type": "json_array"})),
    ]:
        yield "A.invalid." + tag, COMP, {**tokens(1), **opts}, "4xx"
    for tag, opts in [
        ("repetition", dict(repetition_penalty=1.5)),
        ("logit_bias", dict(logit_bias={"17": 80})),
        ("stop_ids", dict(stop_token_ids=[17])),
        ("best_of", dict(best_of=2)),
        ("unknown", dict(unknown_qa_option=17)),
    ]:
        yield "A.ignored." + tag, COMP, {**tokens(1), **opts}, "2xx"
    for tag, ids in [
        ("empty", []),
        ("negative", [-1]),
        ("padding", [248077]),
        ("batch_id", [[1], [2]]),
        ("batch_text", ["a", "b"]),
    ]:
        yield "A.tokenize." + tag, "/tokenize", dict(prompt=ids), "4xx"


def record_case(name, path, body, expect, res):
    status = res["status"]
    ok = 200 <= status <= 299 if expect == "2xx" else 400 <= status <= 499
    if expect == "2xx":
        ok = ok and res.get("usage", {}).get("completion_tokens") == 1
        if name == "A.ok.lp":
            ok = ok and len(res["lp"]["content"][0]["top_logprobs"]) == 3
    output(
        name,
        expect,
        ok,
        path=path,
        status=status,
        kind=res.get("kind"),
        sse=res.get("sse"),
        incomplete=res.get("incomplete"),
        done=res.get("done"),
        returned=res.get("body", {}).get("tokens"),
        choices=res.get("choices"),
        reason=res.get("body", {}).get("error", {}).get("message", "")[:150],
    )
