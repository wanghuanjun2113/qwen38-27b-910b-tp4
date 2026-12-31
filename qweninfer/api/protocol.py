"""HTTP boundary and output decoding for the pinned Qwen ByteLevel tokenizer."""

import codecs
import json
from functools import lru_cache

from qweninfer.engine.scheduler import CONTEXT, TOKEN_COUNT, Sampling

FIELDS = frozenset(
    "model user messages prompt tools tool_choice parallel_tool_calls "
    "chat_template_kwargs add_generation_prompt enable_reasoning_parser include_reasoning "
    "max_tokens max_completion_tokens temperature top_k topK top_p topP seed n "
    "presence_penalty frequency_penalty response_format structured_outputs "
    "enable_thinking thinking_token_budget reasoning_effort "
    "stream stream_options stop ignore_eos cache_salt logprobs top_logprobs "
    "skip_special_tokens".split()
)


TEMPLATE_FLAGS = frozenset(("enable_thinking", "preserve_thinking", "add_vision_id"))
TEMPLATE_FIELDS = TEMPLATE_FLAGS | {"reasoning_effort"}


def remove_unknown_fields(body):
    """Strip only option names on the freshly decoded request, never schema or user data."""
    if not isinstance(body, dict):
        return []
    ignored = []

    def strip(obj, keys, prefix=""):
        if isinstance(obj, dict):
            for key in obj.keys() - keys:
                del obj[key]
                ignored.append(prefix + key[:128])

    strip(body, FIELDS)
    strip(body.get("chat_template_kwargs"), TEMPLATE_FIELDS, "chat_template_kwargs.")
    strip(body.get("stream_options"), {"include_usage"}, "stream_options.")
    if "structured_outputs" in body:
        strip(body["structured_outputs"], {"json"}, "structured_outputs.")
    fmt = body.get("response_format")
    if isinstance(fmt, dict):
        strip(fmt, {"type", "json_schema"}, "response_format.")
        strip(
            fmt.get("json_schema"),
            {"name", "description", "strict", "schema"},
            "response_format.json_schema.",
        )
    tools = body.get("tools")
    if isinstance(tools, list) and len(tools) <= 128:
        for i, tool in enumerate(tools):
            if isinstance(tool, dict):
                prefix = f"tools[{i}]."
                strip(tool, {"type", "function", "custom"}, prefix)
                strip(
                    tool.get("function"),
                    {"name", "description", "parameters", "strict"},
                    prefix + "function.",
                )
                strip(
                    tool.get("custom"),
                    {"name", "description", "format"},
                    prefix + "custom.",
                )
                custom = tool.get("custom")
                if isinstance(custom, dict):
                    strip(custom.get("format"), {"type"}, prefix + "custom.format.")

    def selector(tool, prefix):
        if isinstance(tool, dict):
            strip(tool, {"type", "function", "custom", "allowed_tools"}, prefix)
            for key in ("function", "custom"):
                strip(tool.get(key), {"name"}, prefix + key + ".")

    choice = body.get("tool_choice")
    if isinstance(choice, dict):
        selector(choice, "tool_choice.")
        allowed = choice.get("allowed_tools")
        if isinstance(allowed, dict):
            strip(allowed, {"mode", "tools"}, "tool_choice.allowed_tools.")
            if isinstance(allowed.get("tools"), list):
                for i, item in enumerate(allowed["tools"]):
                    selector(item, f"tool_choice.allowed_tools.tools[{i}].")
    return ignored


def tenant_keys(path):
    if path is None:
        return {}
    mapping = json.loads(path.read_text())
    if (
        not isinstance(mapping, dict)
        or not mapping
        or any(
            not k
            or not k.isascii()
            or any(c.isspace() for c in k)
            or not isinstance(v, str)
            or not v.strip()
            for k, v in mapping.items()
        )
    ):
        raise ValueError(
            "tenant key file must map nonempty bearer keys to tenant names"
        )
    return {"Bearer " + k: v for k, v in mapping.items()}


EFFORT = {
    "none": None,
    "minimal": "low",
    "low": "low",
    "medium": "medium",
    "high": "xhigh",
    "xhigh": "xhigh",
    "max": "xhigh",
}


def chat_options(body):
    """Resolve explicit request controls before applying the server default."""
    effort = body.get("reasoning_effort")
    if effort is not None and (not isinstance(effort, str) or effort not in EFFORT):
        raise ValueError("unsupported reasoning_effort")
    if effort is None and "enable_thinking" not in body:
        return body
    level = EFFORT.get(effort)
    options = body.get("chat_template_kwargs", {}).copy()
    if "enable_thinking" in body:
        options["enable_thinking"] = body["enable_thinking"]
        if not body["enable_thinking"]:
            options.pop("reasoning_effort", None)
        elif level is not None:
            options["reasoning_effort"] = level
        return dict(body, chat_template_kwargs=options)
    if options.get("reasoning_effort", level) != level or options.get(
        "enable_thinking", level is not None
    ) != (level is not None):
        raise ValueError("reasoning_effort conflicts with chat_template_kwargs")
    options["enable_thinking"] = level is not None
    if level is not None:
        options["reasoning_effort"] = level
    return dict(body, chat_template_kwargs=options)


def validate(body, path, model):
    if not isinstance(body, dict):
        raise ValueError("expected one JSON object")
    if body.get("model", model) != model:
        raise ValueError("unknown model")
    chat = "messages" in body
    if chat == ("prompt" in body):
        raise ValueError("exactly one of messages and prompt is required")
    if path != "/tokenize" and chat != (path == "/v1/chat/completions"):
        raise ValueError("input does not match endpoint")
    if not chat and any(
        k in body
        for k in (
            "tools",
            "tool_choice",
            "parallel_tool_calls",
            "chat_template_kwargs",
            "enable_thinking",
            "enable_reasoning_parser",
            "include_reasoning",
            "thinking_token_budget",
            "reasoning_effort",
        )
    ):
        raise ValueError("chat parameters require messages")
    if "user" in body and (not isinstance(body["user"], str) or not body["user"]):
        raise ValueError("user must be a nonempty string")
    if "n" in body and (type(body["n"]) is not int or body["n"] != 1):
        raise ValueError("only n=1 is supported")
    for name in (
        "stream",
        "ignore_eos",
        "skip_special_tokens",
        "enable_thinking",
        "enable_reasoning_parser",
        "include_reasoning",
        "logprobs",
        "add_generation_prompt",
    ):
        if name in body and type(body[name]) is not bool:
            raise ValueError(name + " must be boolean")
    for name in ("presence_penalty", "frequency_penalty"):
        value = body.get(name, 0)
        if type(value) not in (int, float) or not -2 <= value <= 2:
            raise ValueError(name + " must be a number in [-2, 2]")
    budget = body.get("thinking_token_budget")
    if budget is not None and (type(budget) is not int or budget < -1):
        raise ValueError("thinking_token_budget must be nonnegative or -1")
    if budget is not None and budget >= 0 and body.get("logprobs"):
        raise ValueError("thinking_token_budget cannot be combined with logprobs")
    if body.get("include_reasoning") is False and body.get("logprobs"):
        raise ValueError("logprobs may reveal a hidden reasoning token")
    options = body.get("stream_options", {})
    if (
        not isinstance(options, dict)
        or type(options.get("include_usage", False)) is not bool
    ):
        raise ValueError("stream_options accepts only a boolean include_usage")
    if "tools" in body and not isinstance(body["tools"], list):
        raise ValueError("tools must be a list")
    template = body.get("chat_template_kwargs", {})
    if (
        not isinstance(template, dict)
        or any(type(template[k]) is not bool for k in TEMPLATE_FLAGS if k in template)
        or template.get("reasoning_effort", "xhigh") not in ("xhigh", "medium", "low")
    ):
        raise ValueError("invalid or unsupported chat_template_kwargs")
    if "reasoning_effort" in body:
        chat_options(body)
    if "top_logprobs" in body and not body.get("logprobs"):
        raise ValueError("top_logprobs requires logprobs=true")
    lp = body.get("top_logprobs", 1) if body.get("logprobs") else 0
    if body.get("logprobs") and (
        type(lp) is not int or not 1 <= lp <= 20 or body.get("stream")
    ):
        raise ValueError("use non-streaming logprobs with top_logprobs in 1..20")
    stops = body.get("stop")
    if stops is None:
        stops = []
    if isinstance(stops, str):
        stops = [stops]
    if not isinstance(stops, list) or not all(isinstance(w, str) and w for w in stops):
        raise ValueError("stop requires nonempty strings")
    return stops, lp, Sampling.parse(body)


def check_ids(ids):
    if (
        not ids
        or len(ids) > CONTEXT
        or any(type(t) is not int or not 0 <= t < TOKEN_COUNT for t in ids)
    ):
        raise ValueError("expected a nonempty, one-dimensional list of valid token IDs")


# Invert the pinned tokenizer's byte-to-Unicode alphabet. UTF-8 is decoded only
# after joining byte fragments, so a literal U+FFFD and unfinished bytes differ.
_visible = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
_byte_map = {
    256 + j: b for j, b in enumerate(i for i in range(256) if i not in _visible)
}


class ByteTokens:
    def __init__(self, tokenizer):
        special = {
            i for i, t in tokenizer.get_added_tokens_decoder().items() if t.special
        }

        @lru_cache(16384)
        def raw(i):
            return tokenizer.id_to_token(i).translate(_byte_map).encode("latin1")

        self.raw = raw
        self.special = special


class TextStream:
    def __init__(self, table, skip, stops):
        self.raw = table.raw
        self.skip = table.special if skip else ()
        self.decoder = codecs.getincrementaldecoder("utf-8")("replace")
        self.stops = stops
        self.pending = ""
        self.text = ""

    def decode(self, ids, finish):
        data = b"".join(self.raw(i) for i in ids if i not in self.skip)
        return self.decoder.decode(data, final=bool(finish))

    def trim(self, ids, finish):
        # Resolve the earliest *completed* stop, longest on a simultaneous
        # match. A token is charged once even if it contains multiple characters.
        buf = self.pending
        for n, t in enumerate(ids, 1):
            buf += self.decode((t,), finish and n == len(ids))
            best = None
            for word in self.stops:
                start = buf.find(word)
                if start >= 0:
                    match = (start + len(word), start)
                    if best is None or match < best:
                        best = match
            if best is not None:
                self.text = buf[: best[1]]
                self.pending = ""
                return ids[:n], "stop"
        keep = 0
        if not finish:
            for word in self.stops:
                for i in range(min(len(buf), len(word) - 1), keep, -1):
                    if buf.endswith(word[:i]):
                        keep = i
                        break
        self.text = buf[: len(buf) - keep]
        self.pending = buf[len(buf) - keep :]
        return ids, finish
