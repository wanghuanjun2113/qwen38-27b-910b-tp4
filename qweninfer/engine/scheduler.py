"""One owner for KV allocation, per-sequence progress and commit of verified output."""

import hashlib
import secrets
import sys
from array import array
from collections import Counter, deque
from dataclasses import dataclass, field
from pathlib import Path

from qweninfer.cache.prefix_cache import PAGE, PrefixCache

from .policy import select

CONTEXT, SLOTS, CHUNK, WIDTH = 131072, 32, 18432, 32
EOS = {248044, 248046}
TOKEN_COUNT = 248077
WIDTHS = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16, 20, 24, 28, 32)


class PolicyError(ValueError):
    """Rejected before the queue commits any speculative state."""


def decision(fn, remaining, accepted, due, chunk, width):
    try:
        mode, n = fn(remaining, accepted, due, chunk, width)
    except Exception as error:
        raise PolicyError("scheduling policy failed") from error
    if type(n) is int:
        if mode == "prefill" and 0 < n <= min(remaining, chunk):
            return mode, n
        if (
            mode == "decode"
            and accepted
            and n in WIDTHS
            and n <= width
            and (n > 1) == (width > 1)
        ):
            return mode, n
    raise PolicyError("scheduling policy returned an invalid step")


def policy_snapshot(chunk, width, path=Path(__file__).with_name("policy.py")):
    code = path.read_bytes()
    scope = {}
    exec(compile(code, str(path), "exec"), scope)
    if "configure" in scope:
        scope["configure"](width)
    fn = scope["select"]
    if getattr(fn, "lookup", None):
        match, mixed, maximum = fn.lookup
        if (
            not 1 <= match <= 64
            or type(getattr(fn, "anchor", 0)) is not int
            or abs(getattr(fn, "anchor", 0)) > match
            or mixed not in WIDTHS
            or maximum not in WIDTHS
            or not 3 <= mixed <= maximum <= width
        ):
            raise ValueError("bad history plan")
        if getattr(fn, "quota", None):
            small, large = fn.quota
            if (
                any(type(k) is not int for k in fn.quota)
                or small not in WIDTHS
                or large not in WIDTHS
                or not 3 <= small < large <= mixed
            ):
                raise ValueError("bad history quota")
    for remaining in (0, 1, chunk, CONTEXT - 1):
        for n in (0, 1, 4, 16, SLOTS):
            if remaining or n:
                for due in (False, True):
                    for span in (1, width):
                        mode, base = decision(
                            fn, remaining, (span,) * n, due, chunk, width
                        )
                        if (
                            mode == "decode"
                            and getattr(fn, "lookup", None)
                            and not 3 <= base <= mixed
                        ):
                            raise ValueError("invalid proposal width")
    return hashlib.sha256(code).hexdigest(), fn


@dataclass(frozen=True, slots=True)
class Sampling:
    temperature: float
    top_p: float
    top_k: int
    seed: int

    @staticmethod
    def parse(body):
        if ("top_k" in body and "topK" in body) or ("top_p" in body and "topP" in body):
            raise ValueError("pass each sampling option only once")
        t, seed = body.get("temperature", 0), body.get("seed")
        p = body.get("top_p", body.get("topP", 1))
        k = body.get("top_k", body.get("topK", -1))
        if type(t) not in (float, int) or not 0 <= t <= sys.float_info.max:
            raise ValueError("temperature must be finite and nonnegative")
        if type(p) not in (float, int) or not 0 < p <= 1:
            raise ValueError("top_p must be in (0, 1]")
        if type(k) is not int or not -1 <= k <= TOKEN_COUNT:
            raise ValueError(f"top_k must be -1, 0 or 1..{TOKEN_COUNT}")
        if seed is not None and (
            type(seed) is not int or not -(1 << 63) <= seed < (1 << 63)
        ):
            raise ValueError("seed must be a signed 64-bit integer")
        if t == 0 or k == 1:
            return None
        if seed is None:
            seed = secrets.randbits(64)
        return Sampling(float(t), float(p), k if k > 0 else TOKEN_COUNT, seed)


@dataclass(slots=True, eq=False)
class Request:
    prompt: list
    limit: int
    ignore_eos: bool = False
    logprobs: int = 0
    media: object = None
    out: list = field(default_factory=list)
    done: int = 0
    slot: int = -1
    pages: list = field(default_factory=list)
    accepted: int = 1
    namespace: tuple | None = field(default=(), kw_only=True)
    stopper: object = field(default=None, kw_only=True)
    sampling: Sampling | None = field(default=None, kw_only=True)
    control: object = field(default=None, kw_only=True)
    cache_salt: str | None = field(default=None, kw_only=True)
    key: bytes = field(default=b"", init=False)
    scope: tuple = field(default=(), init=False)
    cached: int = 0
    restore: object = None
    fork: bool = False
    cancelled: bool = False
    replies: object = None

    history: bytearray | None = None
    uploaded: int = 0
    capacity: int = field(init=False)

    hint: int = -1

    def continuation(self, n, context, anchor=0):
        # Read only this request's prompt and already committed output.
        if self.history is None:
            self.history = bytearray(array("I", self.prompt))
        data = self.history
        missing = len(data) // 4 - len(self.prompt)
        data.extend(array("I", self.out[missing:]).tobytes())
        if len(data) < 4 * (context + 1):
            return ()
        start = data.rfind(data[-4 * context :], 0, len(data) - 4)
        if anchor and 0 <= self.hint < TOKEN_COUNT:
            predicted = array("I", [self.hint]).tobytes()
            if (
                start < 0
                or start % 4
                or (
                    anchor < 0
                    and data[start + context * 4 : start + context * 4 + 4] != predicted
                )
            ):
                context = abs(anchor)
                needle = data[-4 * context :] + predicted
                start = data.rfind(needle)
        if start < 0 or start % 4:
            return ()
        at = start + 4 * context
        span = data[at : at + 4 * n]
        if not span:
            return ()
        return tuple(memoryview((span * (1 + 4 * n // len(span)))[: 4 * n]).cast("I"))

    def __post_init__(self):
        if self.cache_salt is not None and (
            not isinstance(self.cache_salt, str) or not 0 < len(self.cache_salt) <= 256
        ):
            raise ValueError(
                "cache_salt must be a nonempty string of at most 256 characters"
            )
        if not self.prompt or any(
            type(t) is not int or not 0 <= t < TOKEN_COUNT for t in self.prompt
        ):
            raise ValueError("empty prompt or invalid token ID")
        if (
            type(self.limit) is not int
            or self.limit <= 0
            or self.limit + len(self.prompt) > CONTEXT
        ):
            raise ValueError(f"input and output must fit {CONTEXT} tokens")
        self.capacity = (len(self.prompt) + self.limit + WIDTH - 1 + PAGE - 1) // PAGE
        if self.logprobs and (self.limit != 1 or not 1 <= self.logprobs <= 20):
            raise ValueError("logprobs are available for single-token requests only")


@dataclass(frozen=True)
class Step:
    rows: tuple
    prefill: bool
    width: int
    speculate: bool
    source: int = 0
    proposals: tuple = ()
    regular: int = 0
    preserve: int = 0
    cut: int = 0
    controlled: bool = False

    def lengths(self):
        return (self.source,) * self.regular + (self.width,) * (
            len(self.rows) - self.regular
        )


class Queue:
    def __init__(self, pages, width, chunk=CHUNK, prefix_slots=0):
        if pages < (CONTEXT + WIDTH + PAGE - 1) // PAGE or not 1 <= chunk <= CHUNK:
            raise ValueError("invalid KV or chunk capacity")
        self.pages, self.width, self.chunk = pages, width, chunk
        if not 0 <= prefix_slots <= 256:
            raise ValueError("invalid prefix checkpoint count")
        self.counters = Counter()
        self.prefix = PrefixCache(pages, prefix_slots, self.counters)
        self.free = self.prefix.free
        self.slots = list(reversed(range(SLOTS)))
        self.pending = deque()
        self.active = {}
        self.controlled = 0
        self.decode_due = False
        self.select = select
        self.accepted_per_position = [0] * (width - 1)
        self.offered_per_position = [0] * (width - 1)

    def release(self, r):
        del self.active[r.slot]
        if r.control:
            self.controlled -= 1
        self.slots.append(r.slot)
        self.prefix.unpin(r)
        if not r.out:
            self.prefix.resolve(r, False)
        self.prefix.release(r.pages, True)
        r.slot, r.pages = -1, []

    def promise(self, r):
        # Only the tail after the last cacheable page is guaranteed to be exclusive.
        return r.capacity - ((len(r.prompt) - 1) // PAGE if self.prefix.capacity else 0)

    def match(self, r):
        hit = self.prefix.match(r)
        if not hit:
            return None, 0
        n = len(hit.pages)
        fork = self.width > 1 and hit.following != r.prompt[n * PAGE]
        return hit, n - int(fork)

    def writable_pages(self):
        # Unfinished prefills may write a forked tail. A decoding request has
        # already committed every full page preceding its current position.
        return {
            p
            for r in self.active.values()
            for p in (r.pages[r.done // PAGE :] if r.out else r.pages)
        }

    def backup_candidates(self, r):
        if r.slot < 0 or not r.out or len(self.prefix.entries) < self.prefix.capacity:
            return ()
        if r.limit - len(r.out) <= self.width or not self.stable_decode():
            return ()
        return tuple(
            e
            for e in self.prefix.entries.values()
            if e.pending < 0
            and e.scope == r.scope
            and r.cached < len(e.key) // 4
            and r.key.startswith(e.key)
        )

    def stable_decode(self):
        """No lookup, page allocation, checkpoint write or prefill on this step."""
        return (
            not self.pending
            and bool(self.active)
            and all(
                not r.cancelled and r.out and r.done + WIDTH <= PAGE * len(r.pages)
                for r in self.active.values()
            )
        )

    def schedule(self):
        for r in tuple(self.active.values()):
            if r.cancelled:
                self.release(r)
        # Keep one sequence able to finish. Its private tail covers all remaining
        # growth, even when a different active request still references its prefix.
        owner = max(self.active.values(), key=self.promise, default=None)
        reserve = owner.capacity - len(owner.pages) if owner else 0
        while self.pending and self.slots:
            r = self.pending[0]
            if r.cancelled:
                self.pending.popleft()
                continue
            n = min(r.capacity, (len(r.prompt) + WIDTH - 1 + PAGE - 1) // PAGE + 1)
            hit, share = self.match(r)
            largest = not owner or self.promise(r) > self.promise(owner)
            need = n + (r.capacity - n if largest else reserve)
            if (
                self.prefix.pool is not None
                and r.key
                and self.prefix.promote(r, hit, need, self.width > 1)
            ):
                return None
            if not self.prefix.ensure(need - share, hit):
                if not hit or not self.prefix.ensure(need):
                    break
                hit, share = None, 0
            if largest:
                owner, reserve = r, r.capacity - n
            self.pending.popleft()
            r.slot = self.slots.pop()
            r.pages = self.prefix.allocate(n - share)
            if hit:
                self.prefix.bind(r, hit, share)
            self.active[r.slot] = r
            if r.control:
                self.controlled += 1
        fresh = next((r for r in self.active.values() if not r.out), None)
        # A preceding prefill may have published a checkpoint after this admission.
        if fresh and not fresh.uploaded and fresh.key:
            hit, share = self.match(fresh)
            if hit and len(hit.pages) * PAGE > fresh.done:
                self.prefix.unpin(fresh)
                self.prefix.release(fresh.pages[:share], True)
                del fresh.pages[:share]
                self.prefix.bind(fresh, hit, share)
        ready = []
        for r in self.active.values():
            if not r.out:
                continue
            if r.done + WIDTH > PAGE * len(r.pages):
                if not self.prefix.ensure(1 if r is owner else reserve + 1):
                    self.counters["capacity_stalls"] += 1
                    continue
                r.pages.extend(self.prefix.allocate(1))
                if r is owner:
                    reserve -= 1
                self.counters["page_extensions"] += 1
            ready.append(r)
        decode = tuple(ready)
        if not fresh and not decode:
            return None
        remaining = len(fresh.prompt) - fresh.done if fresh else 0
        accepted = tuple(r.accepted for r in decode)
        mode, n = decision(
            self.select, remaining, accepted, self.decode_due, self.chunk, self.width
        )
        self.decode_due = mode == "prefill"
        if mode == "decode":
            if self.controlled:
                # Only the first MTP proposal is known on the host. Limit a
                # constrained batch to that proposal and one verified target.
                # For budget-only requests retain the normal path up to the
                # boundary and again after the thought has ended.
                controls = [r.control for r in decode if r.control]
                if any(c.needs_rules(min(2, self.width)) for c in controls):
                    return Step(
                        decode,
                        False,
                        min(2, self.width),
                        self.width > 1,
                        controlled=True,
                    )
                left = min(
                    (c.remaining for c in controls if c.remaining is not None),
                    default=self.width,
                )
                if left < self.width:
                    width = max(w for w in WIDTHS if w <= min(left, n))
                    return Step(decode, False, width, self.width > 1)
            options = getattr(self.select, "lookup", None)
            if options and n > 2:
                match, mixed, maximum = options
                if n > mixed:
                    raise PolicyError("invalid mixed width")
                # Keep C10's greedy shapes and history proposals. With sampling,
                # fewer speculative slots pay off before the first mismatch.
                sampled = all(r.sampling is not None for r in decode)
                if sampled:
                    n = min(4, n)
                anchor = getattr(self.select, "anchor", 0)
                spans = tuple(
                    r.continuation(maximum - 1, match, anchor) for r in decode
                )
                hits = sum(map(bool, spans))
                self.counters["history_queries"] += len(decode)
                self.counters["history_matches"] += hits
                if hits == len(decode):
                    return Step(decode, False, maximum, True, 2, spans)
                group_limit = getattr(self.select, "group_limit", 0)
                wide = hits if len(decode) <= group_limit else 0
                quota = getattr(self.select, "quota", None)
                if quota and group_limit < len(decode) <= 2 * group_limit:
                    # Limit the width combinations for large batches. Keep the same row
                    # order within each group so the next state update is predictable.
                    block = max(1, len(decode) // 4)
                    if hits >= block:
                        wide = block
                        n, mixed = quota
                        if sampled:
                            n = min(4, n)
                if wide and n < mixed:
                    if wide == hits:
                        order = sorted(range(len(decode)), key=lambda i: bool(spans[i]))
                    else:
                        ranked = sorted(
                            (i for i, x in enumerate(spans) if x),
                            key=lambda i: (
                                decode[i].accepted,
                                decode[i].hint == spans[i][0],
                            ),
                            reverse=True,
                        )
                        chosen = set(ranked[:wide])
                        order = sorted(range(len(decode)), key=lambda i: i in chosen)
                    return Step(
                        tuple(decode[i] for i in order),
                        False,
                        mixed,
                        True,
                        n,
                        tuple(spans[i] for i in order),
                        len(decode) - wide,
                    )
                size = (
                    mixed if not group_limit and hits and hits * 2 >= len(decode) else n
                )
                return Step(decode, False, size, True, n, spans)
            return Step(decode, False, n, self.width > 1)
        cut, frame = self.prefix.boundary(fresh, n, self.active.values())
        # Keep the ordinary matrix shapes. Only split the recurrent scan at the
        # last page boundary, while the full prompt is still one forward call.
        if not (n == remaining and n - cut <= PAGE):
            n = cut
        draft = self.width > 1 and (fresh.limit > 1 or n < remaining or bool(frame))
        rules = bool(n == remaining and fresh.control and fresh.control.needs_rules(1))
        return Step(
            (fresh,),
            True,
            n,
            draft,
            preserve=frame,
            cut=cut if frame else 0,
            controlled=rules,
        )

    def commit(self, step, outputs):
        # A shape failure is a batch fault. Check all rows before exposing any.
        if len(outputs) != len(step.rows):
            raise RuntimeError("missing or extra result row")
        widths = step.lengths()
        for r, ids, width in zip(step.rows, outputs, widths, strict=True):
            more = step.prefill and r.done + step.width < len(r.prompt)
            if (more and len(ids) > 1) or (
                not more and not 1 <= len(ids) <= (1 if step.prefill else width)
            ):
                raise RuntimeError("invalid verified span")
        for r, ids, width in zip(step.rows, outputs, widths, strict=True):
            if r.cancelled:
                self.release(r)
                continue
            # Validate even the portion beyond EOS/limit before cache publication.
            if any(
                type(token) is not int or not 0 <= token < TOKEN_COUNT for token in ids
            ):
                self.counters["invalid_tokens"] += 1
                self.release(r)
                yield r, [], "error"
                continue
            if step.prefill and not r.uploaded and self.prefix.capacity:
                self.counters["prefix_cache_queries"] += len(r.prompt)
                self.counters["prefix_cache_hits"] += r.cached
                self.counters["prompt_tokens"] += r.cached
                if r.restore:
                    self.counters["prefix_hit_requests"] += 1
                    self.counters["prefix_forks"] += int(r.fork)
                    self.prefix.unpin(r)
            r.uploaded = len(r.pages)
            if step.prefill:
                r.done += step.width
                if step.preserve:
                    self.prefix.publish(
                        r, step.preserve, r.done - step.width + step.cut
                    )
                self.counters["prefill_tokens"] += step.width
                self.counters["prompt_tokens"] += step.width
                if r.done < len(r.prompt):
                    continue
                self.prefix.resolve(r, True)
            if not step.prefill:
                r.accepted = len(ids)
                r.done += len(ids)
                self.counters["replayed_positions"] += len(ids)
                self.counters["replayed_rows"] += 1
                if step.speculate:
                    self.counters["spec_decode_num_drafts"] += 1
                    self.counters["spec_decode_num_draft_tokens"] += width - 1
                    self.counters["spec_decode_num_accepted_tokens"] += len(ids) - 1
                    for pos in range(width - 1):
                        self.offered_per_position[pos] += 1
                    for pos in range(len(ids) - 1):
                        self.accepted_per_position[pos] += 1
            ids = ids[: r.limit - len(r.out)]
            finish = None
            if not r.ignore_eos:
                for i, token in enumerate(ids):
                    if token in EOS:
                        ids, finish = ids[: i + 1], "stop"
                        break
            if not finish and len(r.out) + len(ids) == r.limit:
                finish = "length"
            try:
                if r.stopper is not None:
                    if r.control and r.control.remaining is not None:
                        r.stopper.force_close = r.control.remaining < len(ids)
                    ids, finish = r.stopper.trim(ids, finish)
                if r.control:
                    r.control.commit(ids, r.stopper, finish)
            except (ValueError, RecursionError, OverflowError, RuntimeError):
                # Never publish a failed row as a normal stop, or abort peers.
                self.counters["output_errors"] += 1
                self.release(r)
                yield r, [], "error"
                continue
            if not step.prefill and step.speculate:
                self.counters["verified_positions"] += r.accepted
                self.counters["issued_positions"] += len(ids)
                self.counters["issued_draft_tokens"] += min(r.accepted - 1, len(ids))
            r.out.extend(ids)
            self.counters["generation_tokens"] += len(ids)
            if finish:
                self.release(r)
            yield r, ids, finish

    def metrics(self):
        lines = [
            f'vllm:cache_config_info{{num_gpu_blocks="{self.pages}",block_size="{PAGE}",'
            f'kv_cache_size_tokens="{self.pages * PAGE}",enable_prefix_caching="{bool(self.prefix.capacity)}"}} 1',
            f"vllm:kv_cache_usage_perc {len(self.prefix.live) / self.pages}",
            f"engine:prefix_entries {len(self.prefix.entries)}",
            f"engine:prefix_capacity {self.prefix.capacity}",
            f"engine:prefix_idle_pages {self.pages - len(self.prefix.live) - len(self.free)}",
            f"engine:shared_kv_pages {sum(n > 1 for n in self.prefix.live.values())}",
            f"vllm:num_requests_running {len(self.active)}",
            f"vllm:num_requests_waiting {len(self.pending)}",
        ]
        for key in (
            "prompt_tokens",
            "generation_tokens",
            "num_preemptions",
            "invalid_tokens",
            "history_queries",
            "history_matches",
            "spec_decode_num_drafts",
            "spec_decode_num_draft_tokens",
            "spec_decode_num_accepted_tokens",
            "prefix_cache_queries",
            "prefix_cache_hits",
        ):
            lines.append(f"vllm:{key}_total {self.counters[key]}")
        for name in (
            "output_errors",
            "prefix_hit_requests",
            "prefix_saves",
            "prefix_forks",
            "prefix_evictions",
            "prefill_tokens",
            "replayed_positions",
            "replayed_rows",
            "capacity_stalls",
            "page_extensions",
            "verified_positions",
            "issued_positions",
            "issued_draft_tokens",
        ):
            lines.append(f"engine:{name}_total {self.counters[name]}")
        for pos, count in enumerate(self.accepted_per_position):
            lines.append(
                f'vllm:spec_decode_num_accepted_tokens_per_pos_total{{position="{pos}"}} {count}'
            )
            lines.append(
                f'engine:draft_tokens_per_pos_total{{position="{pos}"}} {self.offered_per_position[pos]}'
            )
        if self.prefix.pool is not None:
            lines.extend(self.prefix.pool.metrics())
        return "\n".join(lines) + "\n"
