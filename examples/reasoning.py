"""Chat completion with request-scoped reasoning. No reasoning text is logged."""

import argparse
import os

from openai import OpenAI

options = argparse.ArgumentParser(description=__doc__)
options.add_argument("prompt", nargs="?", default="Calculate 17 + 25. Reply with only the number.")
options.add_argument("--stream", action="store_true")
options.add_argument("--hide", action="store_true", help="Request final answer only")
options.add_argument("--no-thinking", action="store_true", help="Disable thinking in the template")
args = options.parse_args()


def consume(part):
    fields = part.model_dump(exclude_none=True)
    first, second = fields.get("reasoning"), fields.get("reasoning_content")
    if first != second or (args.hide and (first is not None or second is not None)):
        raise RuntimeError("Unexpected reasoning fields")
    print(fields.get("content", ""), end="", flush=True)
    return len(first or "")


with OpenAI(
    base_url=os.getenv("OPENAI_BASE_URL", "http://127.0.0.1:19094/rest/netrsn/v1/netrsn-qwenlarge"),
    api_key=os.getenv("OPENAI_API_KEY", "local"),
) as client:
    reply = client.chat.completions.create(
        model="qwen3.6",
        messages=[{"role": "user", "content": args.prompt}],
        temperature=0,
        max_tokens=768,
        stream=args.stream,
        extra_body={
            "enable_reasoning_parser": True,
            "include_reasoning": not args.hide,
            "chat_template_kwargs": {
                "enable_thinking": not args.no_thinking,
                "reasoning_effort": "low",
            },
        },
    )
    characters = 0
    finish = None
    if args.stream:
        for event in reply:
            if event.choices:
                choice = event.choices[0]
                characters += consume(choice.delta)
                finish = choice.finish_reason
    else:
        choice = reply.choices[0]
        characters = consume(choice.message)
        finish = choice.finish_reason
    print(f"\nReturned reasoning characters: {characters}. Finish: {finish}")
    if finish != "stop":
        raise SystemExit("Incomplete answer")
