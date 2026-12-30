"""Qwen tool syntax on *committed* text. One parser and one ID sequence per request."""

import json
import uuid

from .tool_request import json_load, parse_tools

OPEN, CLOSE = "<tool_call>", "</tool_call>"
FUNC, END_FUNC = "<function=", "</function>"
PARAM, END_PARAM = "<parameter=", "</parameter>"
THINK, END_THINK = "<think>", "</think>"


def prepare(front, body):
    """Run template rendering and schema preparation in the tokenizer thread."""
    body, policy = parse_tools(body)
    if policy is None:
        ids, media = front.prompt(body)
        return ids, media, None
    if not body.get("add_generation_prompt", True):
        raise ValueError("tool use requires the assistant generation prompt")
    if body.get("logprobs"):
        raise ValueError("tool generation does not support logprobs")
    instructions = []
    if policy.mode != "auto":
        instructions.append("You must call a listed tool in this turn.")
        # Seed a real model continuation. Include the prefix in /tokenize,
        # attention, prefix-cache identity, and prompt token accounting.
        if not policy.thinking:
            policy.prefix = OPEN + "\n"
            if policy.name:
                policy.prefix += FUNC + policy.name + ">\n"
    if policy.parallel:
        instructions.append(
            "For multiple independent requests, make all needed calls in one turn. "
            "Use a separate <tool_call> block for each call."
        )
    else:
        instructions.append("Make at most one tool call in this turn.")
    instructions.append(
        "Use the supplied parameter names. Write arrays and objects as valid JSON."
    )
    if policy.mode == "auto":
        instructions.append(
            "When the tool results already answer the question, use them directly."
        )
    messages = list(body["messages"])
    extra = "\n".join(instructions)
    if messages and messages[0].get("role") == "system":
        msg = messages[0]
        content = msg["content"]
        if isinstance(content, list):
            content = [*content, {"type": "text", "text": "\n\n" + extra}]
        else:
            content += "\n\n" + extra
        messages[0] = dict(msg, content=content)
    else:
        messages.insert(0, {"role": "system", "content": extra})
    ids, media = front.prompt(dict(body, messages=messages), prefix=policy.prefix)
    return ids, media, policy


def dump(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def value_for(schema, raw):
    # Remove only template delimiters. Leading spaces in paths, code and
    # multiline strings and numeric-looking string identifiers are significant.
    raw = raw.removeprefix("\r\n" if raw.startswith("\r\n") else "\n")
    raw = raw.removesuffix("\r\n" if raw.endswith("\r\n") else "\n")
    types = schema.get("type", [])
    types = [types] if isinstance(types, str) else types
    if set(types) == {"string", "null"}:
        return None if raw.strip() == "null" else raw
    if types == ["string"] or (
        not types
        and schema.get("enum")
        and all(isinstance(x, str) for x in schema["enum"])
    ):
        return raw
    # Qwen can spell Python booleans in XML. Never coerce strings or eval code.
    if "boolean" in types and raw.strip() in ("True", "False"):
        return raw.strip() == "True"
    if "null" in types and "string" not in types and raw.strip() == "None":
        return None
    try:
        return json_load(raw)
    except ValueError:
        if types and "string" not in types:
            raise ValueError("tool parameter is not valid JSON") from None
        return raw


class ToolParser:
    """Emit a header on recognition, JSON fields as they close, and a checked end."""

    def __init__(self, policy, decoder=None):
        self.decoder = decoder
        self.text = []
        self.code = None
        self.has_text = False
        self.quoted = self.escaped = False
        self.policy = policy
        self.state = "thinking" if policy.thinking else "text"
        self.buf = ""
        self.calls = []
        self.prefix = policy.prefix
        self.tail = []

    def trim(self, ids, finish):
        # This hook runs after EOS and budget clipping in Queue.commit. Only a
        # complete *parsed* call can end a serial request inside a verified span.
        self.text = []
        size = len(ids) if self.policy.parallel else 1
        try:
            for pos in range(0, len(ids), size):
                chunk = ids[pos : pos + size]
                end = finish if pos + size == len(ids) else None
                if self.decoder.stops:
                    chunk, end = self.decoder.trim(chunk, end)
                    text = self.decoder.text
                else:
                    text = self.decoder.decode(chunk, end)
                events, end = self.feed(text, end)
                self.text.extend(events)
                if end:
                    return ids[: pos + len(chunk)], end
        except (ValueError, RecursionError, OverflowError) as exc:
            # Scope invalid model output to its own request. The shared driver
            # must continue serving the other rows of the same batch.
            self.text = str(exc)
            return ids, "invalid_tool_call"
        return ids, finish

    def _start(self, name):
        if name not in self.policy.specs:
            raise ValueError("unknown or disallowed tool")
        if self.calls and not self.policy.parallel:
            raise ValueError("parallel calls were disabled")
        self.name = name
        self.args = {}
        self.custom = name in self.policy.custom
        self.kind = "custom" if self.custom else "function"
        self.field = "input" if self.custom else "arguments"
        self.key = "call_" + uuid.uuid4().hex[:24]
        delta = dict(index=len(self.calls), id=self.key, type=self.kind)
        delta[self.kind] = {"name": name, self.field: ""}
        return {"tool_calls": [delta]}

    def _part(self, text):
        return {
            "tool_calls": [{"index": len(self.calls), self.kind: {self.field: text}}]
        }

    def _add(self, key, value):
        if not key or key in self.args:
            raise ValueError("empty or duplicate tool parameter")
        self.args[key] = value
        if self.custom:
            if key != "input" or not isinstance(value, str):
                raise ValueError("invalid custom tool input")
            return self._part(value)
        return self._part(
            ("{" if len(self.args) == 1 else ",") + dump(key) + ":" + dump(value)
        )

    def _close(self):
        self.policy.check(self.name, self.args)
        if not self.custom:
            yield self._part("}" if self.args else "{}")
        call = dict(id=self.key, type=self.kind)
        value = self.args["input"] if self.custom else dump(self.args)
        call[self.kind] = {"name": self.name, self.field: value}
        self.calls.append(call)
        self.state = "after"
        if not self.policy.parallel:
            self.buf = ""

    def _until(self, marker):
        # Keep only candidate closing-tag prefixes across chunks. For legacy
        # JSON, a delimiter inside an escaped string is data, not framing.
        pos = 0
        while pos < len(self.buf):
            char = self.buf[pos]
            if self.state == "json":
                if self.escaped:
                    self.escaped = False
                elif self.quoted and char == "\\":
                    self.escaped = True
                elif char == '"':
                    self.quoted = not self.quoted
            if char == "<" and not self.quoted:
                if self.buf.startswith(marker, pos):
                    after = self.buf[pos + len(marker) :]
                    if marker == END_PARAM:
                        # A literal closing tag can be part of the value. A
                        # structural close must lead into the next XML header.
                        head = after.lstrip()
                        if not head or any(
                            t.startswith(head) and len(head) < len(t)
                            for t in (PARAM, END_FUNC)
                        ):
                            break
                        if not head.startswith((PARAM, END_FUNC)):
                            pos += len(marker)
                            continue
                    self.tail.append(self.buf[:pos])
                    self.buf = after
                    result = "".join(self.tail)
                    self.tail.clear()
                    return result
                if len(self.buf) - pos < len(marker) and marker.startswith(
                    self.buf[pos:]
                ):
                    break
            pos += 1
        if pos:
            self.tail.append(self.buf[:pos])
            self.buf = self.buf[pos:]
        return None

    def _text(self, finish):
        # Track fenced and inline Markdown across token boundaries. Its
        # examples and the contents of a thinking block cannot invoke tools.
        i = 0
        while i < len(self.buf):
            c = self.buf[i]
            if self.state != "thinking" and c in ("`", "~"):
                j = i + 1
                while j < len(self.buf) and self.buf[j] == c:
                    j += 1
                if j == len(self.buf) and not finish:
                    break
                if self.code is not None:
                    ch, length = self.code
                    if ch == c and (j - i == length or j - i >= length >= 3):
                        self.code = None
                elif c == "`" or j - i >= 3:
                    self.code = (c, j - i)
                i = j
                continue
            if c != "<" or self.code:
                i += 1
                continue
            tags = (END_THINK,) if self.state == "thinking" else (OPEN, THINK)
            tag = next((t for t in tags if self.buf.startswith(t, i)), None)
            if tag is None:
                if not finish and any(
                    len(self.buf) - i < len(t) and t.startswith(self.buf[i:])
                    for t in tags
                ):
                    break
                i += 1
                continue
            text = self.buf[:i]
            rest = self.buf[i + len(tag) :]
            if tag == OPEN:
                # A literal tag in explanatory prose is not a function header.
                head = rest.lstrip()
                if self.has_text or text.strip():
                    if not finish and (not head or FUNC.startswith(head)):
                        break
                    if not head.startswith((FUNC, "{")):
                        i += len(tag)
                        continue
                self.state = "function"
            else:
                self.state = "text" if tag == END_THINK else "thinking"
                text += tag
            self.buf = rest
            return text
        text, self.buf = self.buf[:i], self.buf[i:]
        if text.strip():
            self.has_text = True
        return text

    def _parse(self, finish):
        while self.buf:
            if self.state in ("text", "thinking"):
                old = self.state
                value = self._text(finish)
                if value:
                    yield {"content": value}
                if self.state == old:
                    return
                continue
            if self.state == "value":
                raw = self._until(END_PARAM)
                if raw is None:
                    return
                schema = self.policy.schema(self.name, self.param)
                yield self._add(self.param, value_for(schema, raw))
                self.state = "param"
                continue
            if self.state == "json":
                raw = self._until(CLOSE)
                if raw is None:
                    return
                obj = json_load(raw)
                if not isinstance(obj, dict) or not isinstance(obj.get("name"), str):
                    raise ValueError("invalid JSON tool call")
                yield self._start(obj["name"])
                args = obj.get("arguments", {})
                if isinstance(args, str):
                    args = json_load(args)
                if not isinstance(args, dict):
                    raise ValueError("expected object tool arguments")
                for key, value in args.items():
                    yield self._add(key, value)
                yield from self._close()
                continue
            self.buf = self.buf.lstrip()
            if not self.buf:
                return
            if self.state == "function" and self.buf.startswith("{"):
                self.state = "json"
                continue
            if self.state == "param" and self.buf.startswith(END_FUNC):
                self.state = "end"
                self.buf = self.buf[len(END_FUNC) :]
                continue
            if self.state in ("after", "end"):
                tag = OPEN if self.state == "after" else CLOSE
                if tag.startswith(self.buf) and len(self.buf) < len(tag):
                    return
                if not self.buf.startswith(tag):
                    raise ValueError("unexpected content after function")
                self.buf = self.buf[len(tag) :]
                if tag == CLOSE:
                    yield from self._close()
                else:
                    self.state = "function"
                continue
            marker = FUNC if self.state == "function" else PARAM
            if self.state == "param" and END_FUNC.startswith(self.buf):
                return
            if marker.startswith(self.buf):
                return
            if not self.buf.startswith(marker):
                raise ValueError("malformed tool call")
            end = self.buf.find(">", len(marker))
            if end < 0:
                if len(self.buf) > 4096:
                    raise ValueError("tool header too long")
                return
            name = self.buf[len(marker) : end].strip()
            self.buf = self.buf[end + 1 :]
            if marker == FUNC:
                yield self._start(name)
                self.state = "param"
            else:
                self.param = name
                self.state = "value"

    def feed(self, text, finish):
        if finish == "stop" and (self.calls or self.state not in ("text", "thinking")):
            text = text.removesuffix("<|im_end|>").removesuffix("<|endoftext|>")
        self.buf += text
        if self.prefix:
            # Accept continuations and models which repeat the complete tag.
            first = self.buf.lstrip()
            if (
                not finish
                and (OPEN.startswith(first) or FUNC.startswith(first))
                and first not in (OPEN, FUNC)
            ):
                return [], None
            if not first.startswith(OPEN):
                self.buf = (OPEN if first.startswith(FUNC) else self.prefix) + self.buf
            self.prefix = ""
        parts = list(self._parse(finish))
        if self.calls and not self.policy.parallel:
            return parts, "tool_calls"
        if not finish:
            return parts, None
        if (
            self.state not in ("text", "thinking", "after")
            or self.state == "after"
            and self.buf
        ):
            if finish == "length":
                return parts, finish
            raise ValueError("incomplete tool call")
        if self.calls:
            return parts, "tool_calls"
        if self.policy.mode != "auto" and finish != "length":
            raise ValueError("model omitted a required call")
        return parts, finish
