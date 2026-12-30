"""Choose spans only. Queue owns allocations, proposals and committed tokens."""


def select(remaining, accepted, decode_due, chunk, width):
    if accepted and (decode_due or not remaining):
        if getattr(select, "lookup", None):
            return "decode", 7
        return "decode", width
    return "prefill", remaining if remaining <= chunk else min(chunk, 16384)


def configure(width):
    # Limit the number of distinct captured shapes when the batch is large.
    if width >= 16:
        select.lookup = (8 if width == 16 else 10, width, width)
        select.group_limit = 8
        select.quota = (5, 16)
