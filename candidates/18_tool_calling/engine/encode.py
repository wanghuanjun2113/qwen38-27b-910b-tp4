"""Exact split points for the pinned tokenizer and chat template only."""

from itertools import chain
import re

# The tokenizer's split pattern cannot consume an ASCII letter or digit and
# the following space in one piece. The leading space belongs on the right.
# None of the 33 added tokens contains a space. NFC cannot compose across it.
boundary = re.compile(r"(?<=[a-zA-Z0-9]) (?=[a-zA-Z0-9])")


def parts(text, stride):
    lo = 0
    while len(text) - lo > stride:
        m = boundary.search(text, lo + stride)
        if not m:
            break
        yield text[lo : m.start()]
        lo = m.start()
    yield text[lo:]


def encode(tokens, text, stride=2048):
    if len(text) < stride * 2:
        return tokens.encode(text, add_special_tokens=False).ids
    splits = list(parts(text, stride))
    if len(splits) == 1:
        return tokens.encode(text, add_special_tokens=False).ids
    batch = tokens.encode_batch_fast(splits, add_special_tokens=False)
    return list(chain.from_iterable(item.ids for item in batch))
