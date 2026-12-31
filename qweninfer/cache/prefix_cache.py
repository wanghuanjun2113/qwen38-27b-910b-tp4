"""Prompt-only checkpoint directory. The scheduler is the sole writer."""

from array import array
from collections import Counter, OrderedDict
from dataclasses import dataclass
from itertools import chain

PAGE = 128


@dataclass(slots=True)
class Entry:
    frame: int
    scope: tuple
    key: bytes
    pages: tuple
    following: int
    pins: int = 0
    pending: int = -1


class PrefixCache:
    def __init__(self, pages, frames, counters):
        self.capacity = frames
        self.counters = counters
        self.entries = OrderedDict()
        self.pool = None
        self.free = list(reversed(range(pages)))
        self.refs = [0] * pages
        self.live = Counter()

    def retain(self, pages, active):
        for p in pages:
            self.refs[p] += 1
            if active:
                self.live[p] += 1

    def release(self, pages, active):
        for p in reversed(pages):
            if active:
                self.live[p] -= 1
                if not self.live[p]:
                    del self.live[p]
            self.refs[p] -= 1
            if not self.refs[p]:
                self.free.append(p)

    def allocate(self, n):
        pages = [self.free.pop() for _ in range(n)]
        self.retain(pages, True)
        return pages

    def evict(self, protect=None):
        for e in self.entries.values():
            if e is not protect and not e.pins:
                del self.entries[e.frame]
                start = len(self.free)
                self.release(e.pages, False)
                if self.pool is not None and e.pending < 0 and self.pool.retire(e):
                    # Prefer untouched pages until the copy fence. Under memory
                    # pressure reuse is legal, but requires a synchronous spill.
                    released = self.free[start:]
                    del self.free[start:]
                    self.free[:0] = released
                self.counters["prefix_evictions"] += 1
                return True
        return False

    def ensure(self, count, protect=None):
        if count > len(self.refs) - len(self.live):
            return False
        while len(self.free) < count:
            if not self.evict(protect):
                return False
        return True

    def clear(self, *, defer_close=False):
        if any(e.pins for e in self.entries.values()):
            raise RuntimeError("prefix restoration pending")
        for e in self.entries.values():
            self.release(e.pages, False)
        self.entries.clear()
        if self.pool is not None:
            if self.pool.load:
                self.release(self.pool.load[2].pages, False)
            items = self.pool.detach()
            if defer_close:
                return items
            self.pool.close(items)

    def reserve_frame(self):
        if len(self.entries) == self.capacity and not self.evict():
            return 0
        if self.pool is not None:
            retired = {e.frame for e in self.pool.retired}
            for i in range(1, self.capacity + 2):
                if i not in self.entries and i not in retired:
                    return i
        return next(i for i in range(1, self.capacity + 1) if i not in self.entries)

    def promote(self, r, hit, need, speculative):
        """Reserve private destinations. Re-enter normal admission after the copy."""
        found = self.pool.find(r, len(hit.key) if hit else 0)
        if not found:
            return False
        tier, item = found
        count = len(item.key) // (4 * PAGE)
        fork = speculative and item.following != r.prompt[count * PAGE]
        # Account for a possible private MTP tail in addition to the usual
        # per-request growth guarantee. A busy pool may always fall back to HBM.
        if not self.ensure(need + int(fork), hit):
            return False
        # Prefer free pages to pages just released by the frame victim.
        # This permits the next prefill to overlap the displaced snapshot.
        pages = tuple(self.free.pop() for _ in range(count))
        frame = self.reserve_frame()
        if not frame:
            self.free.extend(reversed(pages))
            return False
        self.retain(pages, False)
        self.pool.load = (
            tier,
            item,
            Entry(frame, item.scope, item.key, pages, item.following),
        )
        return True

    def finish_promotion(self, success):
        entry = self.pool.load[2]
        self.pool.load = None
        if success:
            self.entries[entry.frame] = entry
        else:
            # A partial copy is never indexed. Its pages are safe to reuse
            # only after all four ranks have finished the attempted import.
            self.release(entry.pages, False)

    def match(self, r):
        if not self.capacity or r.namespace is None or len(r.prompt) <= PAGE:
            return None
        if not r.key:
            r.key = array("I", r.prompt).tobytes()
            # The consistent AIV AllReduce changes its BF16 reduction order above
            # 8 MiB. Until the two-lane path, the segment boundaries depend on n.
            n = len(r.prompt)
            reduction = 0 if n >= 2 * PAGE and n * 5120 * 2 <= 8 << 20 else min(n, 2048)
            r.scope = (
                r.namespace,
                r.cache_salt,
                r.media.identity() if r.media is not None else (),
                reduction,
            )
        # Always execute a non-empty suffix and compute the actual LM head.
        return max(
            (
                e
                for e in self.entries.values()
                if e.pending < 0
                and e.scope == r.scope
                and len(e.key) < len(r.key)
                and r.key.startswith(e.key)
            ),
            key=lambda e: len(e.key),
            default=None,
        )

    def bind(self, r, e, share):
        e.pins += 1
        self.entries.move_to_end(e.frame)
        r.restore = e
        r.cached = r.done = len(e.pages) * PAGE
        r.fork = share != len(e.pages)
        shared = e.pages[:share]
        self.retain(shared, True)
        r.pages[:0] = shared

    def unpin(self, r):
        if r.restore:
            r.restore.pins -= 1
            r.restore = None

    def boundary(self, r, width, peers):
        if not r.key or r.done % PAGE:
            return width, 0
        end = min(r.done + width, len(r.prompt) - 1) // PAGE * PAGE
        if end <= r.done:
            return width, 0
        # Learn common boundaries from both queued prompts and recent branches.
        # An unsaved boundary is computed once before it can be shared.
        waiting = (
            (p.key, len(p.prompt) - 1)
            for p in peers
            if p is not r and not p.uploaded and p.scope == r.scope
        )
        previous = (
            (e.key, len(e.pages) * PAGE)
            for e in self.entries.values()
            if e.pending < 0 and e.scope == r.scope
        )
        shared = r.done
        for key, length in chain(waiting, previous):
            lo = shared // PAGE
            hi = min(end, length) // PAGE
            if hi <= lo or not key.startswith(r.key[: (lo + 1) * PAGE * 4]):
                continue
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if key.startswith(r.key[: mid * PAGE * 4]):
                    lo = mid
                else:
                    hi = mid - 1
            shared = lo * PAGE
            if shared == end:
                break
        if shared > r.done:
            end = shared
        frame = self.reserve_frame()
        return (end - r.done, frame) if frame else (width, 0)

    def publish(self, r, frame, end):
        # The native step has synchronized every rank. No speculative rows are indexed.
        pages = tuple(r.pages[: end // PAGE])
        self.retain(pages, False)
        self.entries[frame] = Entry(
            frame, r.scope, r.key[: end * 4], pages, r.prompt[end], pending=r.slot
        )

    def resolve(self, r, success):
        # A multi-chunk prefill can save intermediate state before its first
        # prediction. Keep those frames private until that prediction is valid.
        for e in tuple(self.entries.values()):
            if e.pending == r.slot:
                if success:
                    e.pending = -1
                    self.counters["prefix_saves"] += 1
                else:
                    del self.entries[e.frame]
                    self.release(e.pages, False)
