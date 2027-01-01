"""OpenAI SDK example. The only executable tool reads a local demo table."""

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor

from openai import OpenAI

DEMO = {"Paris": 12, "Tokyo": 24}
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "lookup_temperature",
            "description": "Look up the demonstration temperature of one city in Celsius.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string", "enum": list(DEMO)}},
                "required": ["city"],
                "additionalProperties": False,
            },
        },
    }
]


def result(call):
    if call.type != "function" or call.function.name != "lookup_temperature":
        raise ValueError("unapproved tool")
    args = json.loads(call.function.arguments)
    if not isinstance(args, dict) or set(args) != {"city"} or args["city"] not in DEMO:
        raise ValueError("unexpected city argument")
    city = args["city"]
    return {
        "role": "tool",
        "tool_call_id": call.id,
        "content": json.dumps({"city": city, "celsius": DEMO[city]}),
    }


def main(stream, serial):
    messages = [
        {
            "role": "user",
            "content": "Use lookup_temperature for Paris and Tokyo. "
            + (
                "Call one city at a time. "
                if serial
                else "Make both calls in one response. "
            )
            + "After you have both results, tell me both temperatures and the warmer city.",
        }
    ]
    with OpenAI(
        base_url=os.getenv("OPENAI_BASE_URL", "http://127.0.0.1:19094/rest/netrsn/v1/netrsn-qwenlarge"),
        api_key=os.environ.get("OPENAI_API_KEY", "local"),
        max_retries=0,
    ) as client:
        api = client.chat.completions
        for turn in range(5):
            opts = dict(
                model="qwen3.6",
                messages=messages,
                tools=TOOLS,
                tool_choice="auto" if turn else "required",
                parallel_tool_calls=not serial,
                temperature=0,
                max_tokens=384,
            )
            if stream:
                with api.stream(**opts) as events:
                    for event in events:
                        if event.type == "content.delta":
                            print(event.delta, end="", flush=True)
                    choice = events.get_final_completion().choices[0]
            else:
                choice = api.create(**opts).choices[0]
            message = choice.message
            if choice.finish_reason == "stop" and not message.tool_calls:
                print("" if stream else message.content)
                return
            calls = message.tool_calls or []
            if choice.finish_reason != "tool_calls" or not calls:
                raise RuntimeError("generation incomplete, no tool will run")
            # Only complete requests are eligible. Never execute stream deltas.
            if len({c.id for c in calls}) != len(calls) or (serial and len(calls) > 1):
                raise RuntimeError("invalid tool call group")
            messages.append(message)
            with ThreadPoolExecutor(max_workers=2) as pool:
                for reply in pool.map(result, calls):
                    print(reply["tool_call_id"], reply["content"])
                    messages.append(reply)
    raise RuntimeError("turn limit exceeded")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--stream", action="store_true")
    p.add_argument("--serial", action="store_true")
    a = p.parse_args()
    main(a.stream, a.serial)
