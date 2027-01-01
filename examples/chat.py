"""Run against a local server with the OpenAI SDK."""
import argparse
import os
import base64
import mimetypes
from pathlib import Path

from openai import OpenAI

parser = argparse.ArgumentParser()
parser.add_argument("prompt", nargs="?", default="请简单介绍你自己。")
parser.add_argument("--image", type=Path)
parser.add_argument("--stream", action="store_true")
parser.add_argument("--temperature", type=float, default=0)
parser.add_argument("--top-k", type=int, default=-1)
parser.add_argument("--top-p", type=float, default=1)
args = parser.parse_args()
content = [{"type": "text", "text": args.prompt}]
if args.image:
    mime = mimetypes.guess_type(args.image.name)[0]
    if not mime or not mime.startswith("image/"):
        parser.error("Expected an image")
    payload = base64.b64encode(args.image.read_bytes()).decode("ascii")
    content.insert(0, {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{payload}"}})
with OpenAI(
    base_url=os.getenv("OPENAI_BASE_URL", "http://127.0.0.1:19094/rest/netrsn/v1/netrsn-qwenlarge"),
    api_key=os.getenv("OPENAI_API_KEY", "local"),
) as client:
    reply = client.chat.completions.create(
        model="qwen3.6", messages=[{"role": "user", "content": content}],
        max_tokens=256, stream=args.stream, temperature=args.temperature, top_p=args.top_p,
        extra_body={"top_k": args.top_k, "chat_template_kwargs":{"enable_thinking":False}})
    if args.stream:
        for event in reply:
            if event.choices:
                print(event.choices[0].delta.content or "", end="", flush=True)
        print()
    else:
        print(reply.choices[0].message.content)
