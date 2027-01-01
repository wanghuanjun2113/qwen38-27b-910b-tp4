"""Dedicated test instance only. Exercise real disconnects and stopped TCP readers."""

import argparse
import concurrent.futures
import json
import socket
import time
import urllib.request

if __package__:
    from .endpoints import endpoint
else:
    from endpoints import endpoint


def post_bytes(body):
    data = json.dumps({"model": "qwen3.6", **body}).encode()
    return (
        f"POST {endpoint('/v1/chat/completions')} HTTP/1.1\r\nHost: 127.0.0.1\r\n".encode()
        + b"Content-Type: application/json\r\nContent-Length: "
        + str(len(data)).encode()
        + b"\r\n\r\n"
        + data
    )


def main(port, slow):
    base = f"http://127.0.0.1:{port}"

    def metrics():
        with urllib.request.urlopen(base + endpoint("/metrics"), timeout=10) as res:
            return {
                k: float(v)
                for k, v in (
                    line.split()
                    for line in res.read().decode().splitlines()
                    if "{" not in line and len(line.split()) == 2
                )
            }

    def drain():
        for _ in range(500):
            data = metrics()
            keys = (
                "vllm:num_requests_running",
                "vllm:num_requests_waiting",
                "engine:held",
                "engine:inflight",
                "vllm:kv_cache_usage_perc",
                "engine:shared_kv_pages",
            )
            if all(data[k] == 0 for k in keys):
                return data
            time.sleep(0.02)
        raise RuntimeError("requests still present after disconnection")

    def peer():
        body = dict(
            messages=[
                dict(role="user", content="Compute 17+25. Reply only with the number.")
            ],
            reasoning_effort="none",
            max_tokens=32,
        )
        with urllib.request.urlopen(
            urllib.request.Request(
                base + endpoint("/v1/chat/completions"),
                data=json.dumps(body).encode(),
                headers={"Content-Type": "application/json"},
            ),
            timeout=20,
        ) as res:
            result = json.load(res)
        assert result["choices"][0]["message"]["content"].strip() == "42"

    def abort(i):
        stream = bool(i % 2)
        body = dict(
            messages=[dict(role="user", content="Write a long article about travel.")],
            stream=stream,
            enable_reasoning_parser=True,
            include_reasoning=False,
            ignore_eos=True,
            max_completion_tokens=8192,
            frequency_penalty=0.2 * (i % 3),
            cache_salt=str(i),
        )
        with socket.create_connection(("127.0.0.1", port), timeout=20) as sock:
            sock.sendall(post_bytes(body))
            if stream:
                assert b"200 OK" in sock.recv(512)
            time.sleep(0.05 + 0.025 * (i % 5))

    before = drain()
    with concurrent.futures.ThreadPoolExecutor(32) as pool:
        list(pool.map(abort, range(96)))
    after = drain()
    peer()
    key = "engine:client_disconnects_total"
    delta = after[key] - before[key]
    print(
        json.dumps(
            {"disconnected": delta, "attempted": 96, "idle": True, "peer": True}
        ),
        flush=True,
    )
    assert delta == 96
    if not slow:
        return

    before = drain()
    # The peer acknowledges a tiny receive window, then never reads a byte.
    body = dict(
        messages=[
            dict(role="user", content="Write a long article on the history of science.")
        ],
        stream=True,
        enable_reasoning_parser=True,
        skip_special_tokens=False,
        ignore_eos=True,
        max_completion_tokens=120000,
        temperature=0.85,
        top_k=40,
        seed=97,
    )
    with socket.socket() as sock:
        sock.settimeout(15)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1024)
        sock.connect(("127.0.0.1", port))
        start = time.monotonic()
        sock.sendall(post_bytes(body))
        key = "engine:io_timeouts_total"
        while time.monotonic() - start < slow:
            time.sleep(0.5)
            m = metrics()
            if m[key] > before[key]:
                break
            if not m["engine:inflight"]:
                raise RuntimeError("slow writer ended unexpectedly")
            if int(time.monotonic() - start) % 15 == 2:
                peer()
        after = drain() if m[key] > before[key] else m
        peer()
        delta = after[key] - before[key]
        print(
            json.dumps(
                {
                    "timed_out": delta,
                    "overflow": after["engine:slow_clients_total"]
                    - before["engine:slow_clients_total"],
                    "peer": True,
                    "seconds": time.monotonic() - start,
                    "generated": after["vllm:generation_tokens_total"]
                    - before["vllm:generation_tokens_total"],
                }
            ),
            flush=True,
        )
        assert delta == 1


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", type=int, default=19094)
    p.add_argument(
        "--slow",
        type=int,
        default=0,
        help="also test a stalled TCP reader, timeout in seconds",
    )
    a = p.parse_args()
    main(a.port, a.slow)
