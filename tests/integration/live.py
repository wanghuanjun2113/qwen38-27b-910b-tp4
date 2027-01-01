"""Small public development probes for a fresh local service. No performance or accuracy verdict."""

import argparse
import base64
import concurrent.futures
import json
import struct
import time
import urllib.request
import zlib

if __package__:
    from .endpoints import endpoint
else:
    from endpoints import endpoint

MODEL = "qwen3.6"
LETTER = "Reply with a single letter. What is the capital of France? A Madrid, B Paris, C Rome, D Tokyo."


def color_png(r, g, b):
    def part(name, data):
        return struct.pack(">I", len(data)) + name + data + struct.pack(">I", zlib.crc32(name + data))

    header = struct.pack(">2I5B", 256, 256, 8, 2, 0, 0, 0)
    pixels = (bytes([0]) + bytes([r, g, b]) * 256) * 256
    png = (
        b"\x89PNG\r\n\x1a\n"
        + part(b"IHDR", header)
        + part(b"IDAT", zlib.compress(pixels))
        + part(b"IEND", b"")
    )
    return "data:image/png;base64," + base64.b64encode(png).decode()


def request(content, count, stream=False, fixed=False, **options):
    body = dict(
        model=MODEL,
        temperature=0,
        max_tokens=count,
        stream=stream,
        ignore_eos=fixed,
        messages=[dict(role="user", content=content)],
        chat_template_kwargs=dict(enable_thinking=False),
        **options,
    )
    if stream:
        body["stream_options"] = {"include_usage": True}
    req = urllib.request.Request(
        url + endpoint("/v1/chat/completions"),
        json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t = time.monotonic()
    result = {}
    with urllib.request.urlopen(req, timeout=300) as response:
        if stream:
            chunks = []
            done = False
            for line in response:
                if line.startswith(b"data: [DONE]"):
                    done = True
                    break
                if not line.startswith(b"data: "):
                    continue
                data = json.loads(line[6:])
                if data.get("usage"):
                    result.update(data["usage"])
                for choice in data["choices"]:
                    delta = choice["delta"].get("content")
                    if delta:
                        result.setdefault("first_s", time.monotonic() - t)
                        chunks.append(delta)
                    if choice.get("finish_reason"):
                        result["finish"] = choice["finish_reason"]
            assert done
            result["text"] = "".join(chunks)
        else:
            data = json.load(response)
            choice = data["choices"][0]
            result.update(data["usage"], text=choice["message"]["content"], finish=choice["finish_reason"])
            if "logprobs" in choice:
                result["top"] = {
                    item["token"]: item["logprob"]
                    for item in choice["logprobs"]["content"][0]["top_logprobs"]
                }
    result["elapsed_s"] = time.monotonic() - t
    assert result["text"].strip() and result["finish"] in ("length", "stop")
    assert result["completion_tokens"] == count if fixed else 1 <= result["completion_tokens"] <= count
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("port", type=int)
    p.add_argument("--vision", action="store_true")
    p.add_argument("--batch", type=int, default=4)
    args = p.parse_args()
    url = f"http://127.0.0.1:{args.port}"
    first = request(LETTER, 1, logprobs=True, top_logprobs=5)
    assert first["text"].strip() == "B" and first["prompt_tokens"] == 37
    request("Calculate 2+2. Reply with just the number.", 16, True)
    prompts = [
        f"Print the first 20 positive integers in order, beginning with {i + 1}." for i in range(args.batch)
    ]
    with concurrent.futures.ThreadPoolExecutor(args.batch) as pool:
        replies = list(pool.map(lambda prompt: request(prompt, 32, True, True), prompts))
    assert request(LETTER, 1)["text"] == first["text"]
    if args.vision:
        images = [
            dict(type="image_url", image_url={"url": color_png(*rgb)}) for rgb in ((255, 0, 0), (0, 0, 255))
        ]
        colors = request(
            [
                *images,
                dict(type="text", text="What are the two colors in order? Reply with only the colors."),
            ],
            96,
        )
        text = colors["text"].lower()
        assert 0 <= text.find("red") < text.find("blue")
    print(urllib.request.urlopen(url + endpoint("/metrics")).read().decode())
