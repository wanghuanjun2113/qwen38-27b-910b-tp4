"""Host-side next-token rules. Proposals never advance committed request state."""

import ctypes as ct

from .scheduler import EOS, TOKEN_COUNT

THINK, END_THINK = 248068, 248069
MASK_SIZE = (TOKEN_COUNT + 31) // 32 * 4


def _mask(tokens, *, exclude=False):
    bits = bytearray([255 if exclude else 0]) * MASK_SIZE
    for token in tokens:
        bits[token >> 3] ^= 1 << (token & 7)
    return bytes(bits)


CLOSE = _mask([END_THINK])
IN_THOUGHT = _mask((*EOS, THINK), exclude=True)


class Rule(ct.Structure):
    """Borrowed only during execute_controlled, one per target position."""

    _fields_ = [
        ("counts", ct.POINTER(ct.c_uint32)),
        ("allowed", ct.c_char_p),
        ("presence", ct.c_double),
        ("frequency", ct.c_double),
        ("prior", ct.c_int),
        ("failed", ct.c_int),
    ]


class Controls:
    def __init__(self, presence, frequency, budget, thinking, structured):
        self.presence = presence
        self.frequency = frequency
        self.counts = (ct.c_uint32 * TOKEN_COUNT)() if presence or frequency else None
        self.remaining = budget if thinking else None
        self.thinking = thinking
        self.reason_tokens = 0
        self.structured = structured

    def needs_rules(self, width):
        return (
            self.counts is not None
            or self.structured is not None
            or self.remaining is not None
            and self.remaining < width
        )

    def mask(self, prior=-1):
        if self.thinking:
            if prior == END_THINK:
                return self.structured.mask() if self.structured else None
            if self.remaining is not None and self.remaining <= int(prior >= 0):
                return CLOSE
            if self.structured:
                return IN_THOUGHT
            return None
        return self.structured.mask(prior) if self.structured else None

    def commit(self, ids, stopper, finish=None):
        if self.counts is not None:
            for token in ids:
                self.counts[token] += 1
        if self.thinking:
            ended = END_THINK in ids
            n = ids.index(END_THINK) if ended else len(ids)
            if not self.structured and hasattr(stopper, "state"):
                # A stop match can withhold or consume the closing delimiter.
                # Its token has already been committed and cannot be forced twice.
                held = ended and (
                    finish == "stop"
                    or "</think>" in stopper.decoder.pending
                    or self.remaining is not None
                    and n == self.remaining
                )
                ended = held or stopper.state != "thinking"
                if not ended:
                    n = len(ids)
            self.reason_tokens += n
            if ended:
                self.thinking = False
                self.remaining = None
            elif self.remaining is not None:
                self.remaining = max(0, self.remaining - n)


def prepare_rules(step):
    # The first proposal is saved in both Output.preview and the device's
    # draft slot. A second target can commit iff the first target equals it.
    width = 1 if step.prefill else step.width
    if width > 2 or step.regular or step.proposals:
        raise RuntimeError("untracked speculative position in controlled step")
    rules = (Rule * (len(step.rows) * width))()
    for i, r in enumerate(step.rows):
        c = r.control
        if not c:
            continue
        for offset in range(width):
            prior = r.hint if offset else -1
            if offset and not 0 <= prior < TOKEN_COUNT:
                raise RuntimeError("missing draft preview")
            entry = rules[i * width + offset]
            entry.counts = c.counts
            entry.presence = c.presence
            entry.frequency = c.frequency
            entry.prior = prior
            try:
                entry.allowed = c.mask(prior)
            except (ValueError, RuntimeError):
                # A grammar failure affects only this position and request.
                entry.failed = 1
                entry.allowed = bytes(MASK_SIZE)
    return rules
