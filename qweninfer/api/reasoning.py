"""Split Qwen reasoning on committed UTF-8 text, before interpreting tool calls."""

THINK, END_THINK = "<think>", "</think>"
OPEN, FUNC = "<tool_call>", "<function="


def reasoning_mode(body):
    """None preserves the legacy wire format, False always suppresses reasoning."""
    include = body.get("include_reasoning", True)
    if include and not body.get("enable_reasoning_parser", "include_reasoning" in body):
        return None
    return include


def aliases(text):
    return {"reasoning": text, "reasoning_content": text}


class _CodeSpans:
    """Track Markdown quoting without retaining an entire code block or line."""

    def __init__(self):
        self.inline = 0
        self.fence = None
        self.indent = 0
        self.escaped = False
        self.run = 0
        self.marker = ""
        self.closing = False

    def _end_run(self):
        # Only an entire fence line can end a block. Counts in the middle
        # of strings such as print("```") have no structural significance.
        if self.fence:
            ch, size = self.fence
            self.closing = self.indent <= 3 and ch == self.marker and self.run >= size
        elif self.inline:
            if self.marker == "`" and self.run == self.inline:
                self.inline = 0
        elif self.indent <= 3 and self.run >= 3:
            self.fence = self.marker, self.run
        elif self.marker == "`":
            self.inline = self.run
        self.indent = 4
        self.run = 0

    def literal(self, char):
        if self.run and char != self.marker:
            self._end_run()
        if char in "\r\n":
            if self.closing:
                self.fence = None
            self.closing = self.escaped = False
            self.indent = 0
        else:
            if char not in " \t":
                self.closing = False
            if char in "`~" and not self.escaped:
                self.marker = char
                self.run += 1
                return True
            self.indent = min(self.indent + 1, 4) if char == " " else 4
            self.escaped = (
                char == "\\" and not self.escaped and not self.inline and not self.fence
            )
        return bool(self.inline or self.fence)


class ReasoningParser:
    """Per-request scanner. A generation prompt can already contain the opening tag."""

    def __init__(self, decoder, thinking, include, *, tools=False):
        self.decoder = decoder
        self.include = include
        self.tools = tools
        self.state = "thinking" if thinking else "text"
        self.depth = int(thinking)
        self.implicit = thinking
        self.separator = False
        self.force_close = False
        self.buf = ""
        self.code = _CodeSpans()
        self.has_text = False
        self.text = []

    def trim(self, ids, finish):
        # Queue.commit already applied EOS and the request's length limit.
        if self.decoder.stops:
            ids, finish = self.decoder.trim(ids, finish)
            chunk = self.decoder.text
        else:
            chunk = self.decoder.decode(ids, finish)
        self.text = self.feed(chunk, finish)
        return ids, finish

    def feed(self, text, finish=None):
        self.buf += text
        return list(self._leading(finish))

    def _leading(self, finish):
        # On a function opener leave the remaining buffer to ToolParser. In
        # particular, strings inside an argument are never scanned for tags.
        while self.buf and self.state in ("text", "thinking"):
            if self.separator:
                # The Qwen chat template ends the thought with two LF bytes.
                # Wait for a split pair. Never strip the actual answer.
                if self.buf == "\n" and not finish:
                    return
                self.buf = self.buf.removeprefix("\n\n")
                self.separator = False
            before = len(self.buf)
            previous = self.state
            value = self._text(finish)
            self.separator = (
                previous == "thinking"
                and self.state == "text"
                and self.include is not None
            )
            if value:
                if value.strip():
                    self.implicit = False
                    self.has_text = True
                if previous == "text" or self.include is None:
                    yield {"content": value}
                elif self.include:
                    yield aliases(value)
            if len(self.buf) == before:
                return

    def _text(self, finish):
        # Track fenced and inline Markdown across token boundaries. Its
        # examples and the contents of a thinking block cannot invoke tools.
        i = 0
        while i < len(self.buf):
            c = self.buf[i]
            if (
                self.force_close
                and c == "<"
                and self.state == "thinking"
                and self.buf.startswith(END_THINK, i)
            ):
                # The budget may expire inside a quoted fragment. The forced
                # model delimiter must still resume the final answer channel.
                self.code = _CodeSpans()
                self.depth = 1
                self.force_close = False
            if self.code.literal(c) or c != "<":
                i += 1
                continue
            if self.state == "thinking":
                tags = (END_THINK,) if self.include is None else (END_THINK, THINK)
            else:
                tags = (OPEN, THINK) if self.tools else (THINK,)
                if self.include is not None:
                    tags += (END_THINK,)
            tag = next((t for t in tags if self.buf.startswith(t, i)), None)
            if tag is None:
                if any(
                    len(self.buf) - i < len(t) and t.startswith(self.buf[i:])
                    for t in tags
                ):
                    if not finish:
                        break
                    if self.include is not None and self.state == "thinking":
                        self.buf = self.buf[:i]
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
                # The first explicit opener may repeat the one in the prompt.
                # A later nested block must not expose the outer block early.
                if tag == THINK:
                    if not self.implicit or text.strip():
                        self.depth += 1
                else:
                    self.depth = max(0, self.depth - 1)
                self.implicit = False
                self.state = "thinking" if self.depth else "text"
                self.code = _CodeSpans()
                if self.include is None:
                    text += tag
            self.buf = rest
            return text
        text, self.buf = self.buf[:i], self.buf[i:]
        return text
