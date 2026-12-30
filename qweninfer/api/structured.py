"""JSON Schema constraints over the final answer, including MTP look-ahead."""

import json
import re
from threading import Lock

from qweninfer.engine.controls import END_THINK, MASK_SIZE
from qweninfer.engine.scheduler import EOS, TOKEN_COUNT

from .reasoning import aliases
from .tool_calling.request import _validator, json_load


def response_schema(body):
    fmt = body.get("response_format")
    direct = body.get("structured_outputs")
    if direct is not None:
        if fmt is not None or not isinstance(direct, dict) or set(direct) != {"json"}:
            raise ValueError("use only structured_outputs.json or response_format")
        schema = direct["json"]
        if isinstance(schema, str):
            schema = json.loads(schema)
    elif fmt is None or fmt == {"type": "text"}:
        return None
    elif fmt == {"type": "json_object"}:
        return {"type": "object"}
    else:
        if (
            not isinstance(fmt, dict)
            or set(fmt) != {"type", "json_schema"}
            or fmt["type"] != "json_schema"
        ):
            raise ValueError(
                "expected response_format type text, json_object or json_schema"
            )
        spec = fmt["json_schema"]
        if (
            not isinstance(spec, dict)
            or spec.keys() - {"name", "description", "schema", "strict"}
            or not isinstance(spec.get("name"), str)
            or not re.fullmatch("[a-zA-Z0-9_-]{1,64}", spec["name"])
            or not isinstance(spec.get("description", ""), str)
            or type(spec.get("strict", False)) is not bool
        ):
            raise ValueError("invalid response_format.json_schema")
        schema = spec.get("schema")
    if not isinstance(schema, dict):
        raise ValueError("JSON schema must be an object")
    return schema


class Compiler:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.lock = Lock()
        self.ll = None

    def prepare(self, schema):
        from llguidance import LLMatcher, LLParserLimits, LLTokenizer

        if (
            len(json.dumps(schema, ensure_ascii=False, allow_nan=False).encode())
            > 65536
        ):
            raise ValueError("JSON schema exceeds 64 KiB")
        # Use the same local-reference-only registry as tool arguments.
        validator = _validator(schema, False)
        try:
            grammar = LLMatcher.grammar_from_json_schema(
                schema, overrides={"whitespace_flexible": False, "coerce_one_of": False}
            )
            with self.lock:
                if self.ll is None:
                    # Only the grammar's tokenizer is adapted. Keep the EOS
                    # indices, but make their spellings impossible in JSON
                    # (raw NUL), so literal Qwen tags use ordinary BPE bytes.
                    data = json.loads(self.tokenizer.to_str())
                    # NFC would change exact const and enum string values.
                    data["normalizer"] = None
                    data["added_tokens"] = [
                        dict(t, content="\x00" + str(t["id"]))
                        for t in data["added_tokens"]
                        if t["id"] <= max(EOS)
                    ]
                    self.ll = LLTokenizer(
                        json.dumps(data, ensure_ascii=False),
                        n_vocab=TOKEN_COUNT,
                        eos_token=sorted(EOS, reverse=True),
                    )
            matcher = LLMatcher(
                self.ll,
                grammar,
                log_level=0,
                limits=LLParserLimits(verbose_errors=False),
            )
            if matcher.is_error() or matcher.get_grammar_warnings():
                raise ValueError("unsupported JSON schema")
        except (TypeError, RuntimeError, OverflowError, ValueError) as error:
            raise ValueError("unsupported or unsatisfiable JSON schema") from error
        return matcher, validator


class StructuredStream:
    """Use token boundaries for channel changes. Never scan inside JSON strings."""

    def __init__(self, compiled, decoder, chat, include, thinking):
        self.matcher, self.validator = compiled
        self.decoder = decoder
        self.chat = chat
        self.include = include
        self.thinking = thinking
        self.parts = []
        self.complete = False
        self.text = None

    def mask(self, prior=-1):
        matcher = self.matcher
        if prior >= 0:
            if prior in EOS:
                return None
            # A rejected draft must not mutate the real grammar or poison
            # the next request. An impossible branch will never be committed.
            matcher = matcher.deep_copy()
            if not matcher.consume_token(prior):
                return None
        bits = matcher.compute_bitmask()
        if matcher.is_error() or len(bits) != MASK_SIZE:
            raise ValueError("could not compute the JSON token mask")
        return bits

    def trim(self, ids, finish):
        events = []
        answer = ids
        if self.thinking:
            end = ids.index(END_THINK) if END_THINK in ids else len(ids)
            thought = self.decoder.decode(ids[:end], finish or end < len(ids))
            if thought and self.include:
                events.append(aliases(thought))
            self.thinking = end == len(ids)
            answer = ids[end + 1 :]
        if self.thinking:
            if finish == "stop":
                raise ValueError("missing JSON answer")
            self.text = events
            return ids, finish
        for token in answer:
            if token in EOS:
                if not self.matcher.is_accepting():
                    raise ValueError("incomplete JSON")
            elif not self.matcher.consume_token(token):
                raise ValueError("invalid token for JSON grammar")
        value = self.decoder.decode(answer, finish)
        if value:
            self.parts.append(value)
            events.append({"content": value})
        self.text = events if self.chat else value
        self.complete = bool(finish) and self.matcher.is_accepting()
        if finish == "stop" and not self.complete:
            raise ValueError("incomplete JSON result")
        return ids, finish

    def valid(self):
        try:
            return self.validator.is_valid(json_load("".join(self.parts)))
        except Exception:
            # Invalid numbers, duplicate keys or an evaluator failure must
            # never turn into a successful completion.
            return False
