"""Parse a constrained final answer. Requires the OpenAI SDK and Pydantic."""

import os

from openai import OpenAI
from pydantic import BaseModel


class Answer(BaseModel):
    answer: int


with OpenAI(
    base_url=os.getenv("OPENAI_BASE_URL", "http://127.0.0.1:19094/rest/netrsn/v1/netrsn-qwenlarge"),
    api_key=os.getenv("OPENAI_API_KEY", "local"),
) as client:
    result = client.chat.completions.parse(
        model="qwen3.6",
        messages=[
            {
                "role": "user",
                "content": "Calculate 17+25. Return the JSON field answer.",
            }
        ],
        response_format=Answer,
        temperature=0,
        max_completion_tokens=128,
        presence_penalty=0.15,
        frequency_penalty=0.1,
        reasoning_effort="low",
        extra_body={"thinking_token_budget": 16, "include_reasoning": False},
    )
    choice = result.choices[0]
    if choice.finish_reason != "stop" or choice.message.parsed is None:
        raise RuntimeError("Incomplete response")
    print(choice.message.parsed.model_dump_json())
    print("Generated tokens", result.usage.completion_tokens)
    print("Reasoning tokens", result.usage.completion_tokens_details.reasoning_tokens)
