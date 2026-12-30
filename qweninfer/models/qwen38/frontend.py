import json

from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer

from .tokenizer import encode


def invalid(message):
    raise ValueError(message)


class Frontend:
    def __init__(self, model, media_root=None):
        self.tokens = Tokenizer.from_file(str(model / "tokenizer.json"))
        self.media_root = media_root
        env = ImmutableSandboxedEnvironment(
            trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"]
        )
        env.globals["raise_exception"] = invalid
        env.filters["tojson"] = lambda x, **kw: json.dumps(x, ensure_ascii=False, **kw)
        self.template = env.from_string((model / "chat_template.jinja").read_text())

    def prompt(self, body, *, prefix=""):
        images = []
        if "messages" in body:
            messages = body["messages"]
            if not isinstance(messages, list) or not messages:
                raise ValueError("messages must be a nonempty list")
            for index, message in enumerate(messages):
                if not isinstance(message, dict):
                    raise ValueError("invalid message")
                if message.get("role") not in (
                    "system",
                    "user",
                    "assistant",
                    "tool",
                    "developer",
                ):
                    raise ValueError("invalid message role")
                if "reasoning" in message or "reasoning_content" in message:
                    if message["role"] != "assistant":
                        raise ValueError(
                            "reasoning fields require an assistant message"
                        )
                    primary, alias = (
                        message.get("reasoning"),
                        message.get("reasoning_content"),
                    )
                    if any(
                        x is not None and not isinstance(x, str)
                        for x in (primary, alias)
                    ):
                        raise ValueError("assistant reasoning must be a string or null")
                    if primary is not None:
                        if alias is not None and primary != alias:
                            raise ValueError("conflicting assistant reasoning fields")
                        if alias is None:
                            if messages is body["messages"]:
                                messages = messages.copy()
                            messages[index] = dict(message, reasoning_content=primary)
                content = message.get("content")
                if not isinstance(content, (str, list)) and not (
                    message["role"] == "assistant" and message.get("tool_calls")
                ):
                    raise ValueError("missing or invalid message content")
                if isinstance(content, list):
                    for item in content:
                        if item.get("type") == "image_url":
                            images.append(item["image_url"]["url"])
                        elif item.get("type") != "text" or not isinstance(
                            item.get("text"), str
                        ):
                            raise ValueError("unsupported media type")
            options = body.get("chat_template_kwargs") or {}
            text = self.template.render(
                messages=messages,
                tools=body.get("tools"),
                add_generation_prompt=body.get("add_generation_prompt", True),
                **options,
            ) + prefix
        else:
            text = body.get("prompt")
            if isinstance(text, list):
                return text, None
        if not isinstance(text, str):
            raise ValueError("expected text or token IDs")
        ids = encode(self.tokens, text)
        if not images:
            return ids, None
        from .vision import prepare_images

        return prepare_images(ids, images, self.media_root)

    def probabilities(self, logits, token, count):
        import numpy as np

        x = (np.ctypeslib.as_array(logits).astype(np.uint32) << 16).view(np.float32)
        x -= np.max(x)
        x -= np.log(np.exp(x).sum(dtype=np.float64))
        top = np.argsort(-x, kind="stable")[:count]

        def entry(idx):
            s = self.tokens.decode([int(idx)], skip_special_tokens=False)
            return dict(token=s, logprob=float(x[idx]), bytes=list(s.encode()))

        return dict(
            content=[dict(**entry(token), top_logprobs=[entry(i) for i in top])]
        )
