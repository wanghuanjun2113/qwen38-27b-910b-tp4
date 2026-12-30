"""Offline Qwen parser regression. Set PYTHONPATH to either checkout; uses synthetic text only."""

import hashlib
import inspect
import json
import sys
from collections import Counter
from pathlib import Path

from qweninfer.api.reasoning import ReasoningParser
from qweninfer.api.tool_calling.parser import ToolParser
from qweninfer.api.tool_calling.request import parse_tools

HIDDEN, FINAL = "INTERNAL_FIXTURE", "FINAL_42"
THINK, END = "<think>", "</think>"
TICK = chr(96)
FAKE = "<tool_call><function=ping></function></tool_call>"
REAL = "<tool_call><function=pong></function></tool_call>"


def cases():
    # (case, prompt leaves thought open, committed text, expected thought,
    # expected ordinary text, expect an actual call). Both functions are
    # declared so accidental execution cannot hide behind an unknown name.
    for m, width in [(TICK, 3), ("~", 3), (TICK, 4)]:
        group = ("tick" if m == TICK else "tilde") + str(width)
        fence = m * width
        for label, line in [
            ("quoted", 'print("' + fence + '")'),
            ("suffix", fence + "suffix"),
            ("indent4", "    " + fence),
            ("shorter", m * (width - 1)),
        ]:
            # None of those lines closes the fenced literal. Only a real
            # closing fence may terminate the code example.
            demo = fence + "python\n" + line + '\nprint("</think>")\n' + HIDDEN
            close = "\n" + fence + "\n"
            base = group + "." + label
            thought = demo + close
            yield base + ".hidden", True, thought + END + FINAL, thought, FINAL, False
            thought = demo + "\n" + FAKE + close
            yield base + ".fake", True, thought + END + FINAL, thought, FINAL, False
            yield base + ".real", True, thought + END + REAL, thought, "", True
            literal = fence + "xml\n" + line + "\n" + FAKE + close
            yield base + ".shown", False, literal + FINAL, "", literal + FINAL, False
        for indent, n in [(0, width), (1, width), (3, width + 1)]:
            block = (
                " " * indent
                + fence
                + "xml\n"
                + END
                + FAKE
                + "\n"
                + " " * indent
                + m * n
                + "  \n"
            )
            yield group + f".close{indent}", True, block + END + REAL, block, "", True
    for n in (1, 2, 3):
        mark = TICK * n
        literal = "see " + mark + END + FAKE + mark + " now"
        yield f"inline{n}.thought", True, literal + END + FINAL, literal, FINAL, False
        yield f"inline{n}.shown", False, literal + FINAL, "", literal + FINAL, False
        yield f"inline{n}.then", False, literal + REAL, "", literal, True
    for n in (1, 2, 3, 4):
        prefix = "example" + "\\" * n + TICK
        if n % 2:
            yield (
                f"escaped{n}.answer",
                False,
                prefix + THINK + HIDDEN + END + FINAL,
                HIDDEN,
                prefix + FINAL,
                False,
            )
            yield (
                f"escaped{n}.thought",
                True,
                prefix + END + FINAL,
                prefix,
                FINAL,
                False,
            )
            yield f"escaped{n}.tool", True, prefix + END + REAL, prefix, "", True
        else:
            literal = prefix + FAKE + END + TICK
            yield f"escaped{n}.even", True, literal + END + FINAL, literal, FINAL, False


def policy(thinking, parallel):
    tools = [{"type": "function", "function": {"name": x}} for x in ("ping", "pong")]
    request = dict(
        messages=[dict(role="user", content="fixture")],
        tools=tools,
        chat_template_kwargs={"enable_thinking": thinking},
        parallel_tool_calls=parallel,
    )
    return parse_tools(request)[1]


def check(case, kind, show, size, plans):
    name, thinking, emitted, hidden, answer, real = case
    plain = kind == "plain"
    parser = (
        ReasoningParser(None, thinking, show)
        if plain
        else ToolParser(plans[thinking, kind], include=show)
    )
    text, thought, names = [], [], []
    finish = None
    for i in range(0, len(emitted), size):
        chunk = emitted[i : i + size]
        flag = "stop" if i + size >= len(emitted) else None
        if plain:
            parts, finish = parser.feed(chunk, flag), flag
        else:
            parts, finish = parser.feed(chunk, flag)
        for event in parts:
            if "reasoning" in event or "reasoning_content" in event:
                if not show or event.get("reasoning") != event.get("reasoning_content"):
                    return "aliases"
                thought.append(event["reasoning"])
            text.append(event.get("content", ""))
            for fragment in event.get("tool_calls", []):
                if "name" in fragment["function"]:
                    names.append(fragment["function"]["name"])
        if finish:
            break
    if "ping" in names:
        return "unwanted_call"
    if HIDDEN in "".join(text):
        return "leaked"
    if names != (["pong"] if real else []) or finish != (
        "tool_calls" if real else "stop"
    ):
        return "tool_result"
    if "".join(text) != answer:
        return "content"
    if "".join(thought) != (hidden if show else ""):
        return "reasoning"
    return "ok"


def main():
    plans = {
        (t, k): policy(t, k == "parallel")
        for t in (True, False)
        for k in ("serial", "parallel")
    }
    counts = Counter()
    fixtures = list(cases())
    for case in fixtures:
        for kind in ("plain", "serial", "parallel"):
            if kind == "plain" and case[-1]:
                continue
            for show in (False, True):
                for size in (1, 7, 32, len(case[2])):
                    try:
                        outcome = check(case, kind, show, size, plans)
                    except Exception as exc:
                        outcome = type(exc).__name__
                    counts[outcome] += 1
                    if outcome != "ok":
                        print(
                            json.dumps(
                                dict(
                                    case=case[0],
                                    kind=kind,
                                    show=show,
                                    width=size,
                                    outcome=outcome,
                                )
                            )
                        )

    def sha(path):
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()

    print(
        json.dumps(
            dict(
                summary=True,
                source=sha(inspect.getfile(ReasoningParser)),
                suite=sha(__file__),
                cases=len(fixtures),
                checks=sum(counts.values()),
                outcomes=counts,
            )
        )
    )
    return int(len(counts) != 1 or "ok" not in counts)


if __name__ == "__main__":
    sys.exit(main())
