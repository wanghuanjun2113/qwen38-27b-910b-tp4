"""Process-local spill tiers for committed TP prefixes. One device submitter owns I/O."""

import fcntl
import mmap
import os
import tempfile
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from .prefix_cache import PAGE
from .resources import (
    AUTO,
    MIB,
    available_memory,
    budget,
    choose_disk,
    disk_free,
    ssd_file_limit,
)

# A logical transfer never allocates a full long-context snapshot as SSD staging.
GROUP = 16


def aligned(size):
    return (size + 4095) & ~4095


def _buffer(size):
    # Leave page size to Linux. Explicit MADV_HUGEPAGE forces synchronous
    # compaction on hosts configured for madvise-only defragmentation.
    return mmap.mmap(-1, aligned(size), flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)


@dataclass(slots=True)
class Record:
    scope: tuple
    key: bytes
    following: int
    size: int
    chunks: list
    file: object = None

    def close(self):
        if self.file is not None:
            try:
                self.file.close()
            except OSError:
                pass
        for buf, _ in self.chunks:
            if buf is not None:
                buf.close()
        self.chunks.clear()


class Tier:
    def __init__(self, name, capacity, reserve, available, counters):
        self.name = name
        self.capacity = capacity
        self.reserve = reserve
        self.available = available
        self.used = 0
        self.records = OrderedDict()
        self.index = {}
        self.counters = counters

    def count(self, key, n=1):
        self.counters[f"kv_pool_{self.name}_{key}"] += n

    def touch(self, entry):
        item = self.index.get((entry.scope, entry.key[: 4 * PAGE]), {}).get(entry.key)
        if item is None:
            return False
        self.records.move_to_end(id(item))
        return True

    def add(self, item):
        bucket = self.index.setdefault((item.scope, item.key[: 4 * PAGE]), {})
        bucket[item.key] = item
        self.records[id(item)] = item
        self.used += item.size
        self.count("stores")
        self.count("stored_bytes", item.size)

    def pop(self, item):
        del self.records[id(item)]
        bucket = item.scope, item.key[: 4 * PAGE]
        del self.index[bucket][item.key]
        if not self.index[bucket]:
            del self.index[bucket]
        self.used -= item.size

    def match(self, scope, key, minimum):
        bucket = self.index.get((scope, key[: 4 * PAGE]))
        if not bucket:
            return None
        return max(
            (
                r
                for k, r in bucket.items()
                if minimum < len(k) < len(key) and key.startswith(k)
            ),
            key=lambda r: len(r.key),
            default=None,
        )

    def detach(self):
        items = list(self.records.values())
        self.records.clear()
        self.index.clear()
        self.used = 0
        return items

    def metrics(self):
        prefix = "kv_pool_" + self.name + "_"
        yield f"engine:{prefix}capacity_bytes {self.capacity}"
        yield f"engine:{prefix}used_bytes {self.used}"
        yield f"engine:{prefix}entries {len(self.records)}"
        for key in (
            "hits",
            "hit_tokens",
            "stores",
            "stored_bytes",
            "loaded_bytes",
            "evictions",
            "errors",
            "store_us",
            "load_us",
        ):
            yield f"engine:{prefix}{key}_total {self.counters[prefix + key]}"


class PrefixPool:
    def __init__(self, native, counters, dram, ssd, directory, memory):
        self.native = native
        self.counters = counters
        self.directory = directory
        self.page_bytes, self.frame_bytes = native.prefix_layout()
        self.dram = Tier("dram", *dram, memory, counters)
        self.ssd = Tier("ssd", *ssd, lambda: disk_free(directory), counters)
        self.file_ceiling = ssd_file_limit() if self.ssd.capacity else 0
        self.file_limit = self.file_ceiling
        self.retired = []
        self.backing = 0
        self.cancel_backup = False
        self.load = None
        self.windows = [None, None]
        self.window_bytes = 0
        self.progress = 0.0

    @classmethod
    def create(cls, native, counters, args):
        dram = getattr(args, "dram_mib", 0)
        ssd = getattr(args, "ssd_mib", 0)
        if not (dram or ssd):
            return None
        directory = choose_disk(getattr(args, "ssd_dir", None)) if ssd else None
        if not directory:
            if ssd and ssd != AUTO:
                raise ValueError("no writable SSD for the requested KV pool")
            ssd = 0
        mem = available_memory() if dram else 0
        free = disk_free(directory) if directory else 0
        pool = cls(
            native,
            counters,
            budget(dram, mem, 70),
            budget(ssd, free, 80),
            directory,
            available_memory,
        )
        print(
            f"KV pool TP4: DRAM {pool.dram.capacity // MIB} MiB (available {mem} bytes), "
            f"SSD {pool.ssd.capacity // MIB} MiB (available {free} bytes) at {directory}",
            flush=True,
        )
        return pool if pool.dram.capacity or pool.ssd.capacity else None

    def cost(self, n):
        return aligned(self.frame_bytes) + n * self.page_bytes

    def retire(self, entry):
        if self.dram.touch(entry):
            self.counters["kv_pool_dram_writes_avoided"] += 1
            return False
        if self.cost(len(entry.pages)) <= max(self.dram.capacity, self.ssd.capacity):
            self.retired.append(entry)
            return True
        self.counters["kv_pool_skips"] += 1
        return False

    def find(self, request, minimum):
        first = self.dram.match(request.scope, request.key, minimum)
        second = self.ssd.match(
            request.scope, request.key, len(first.key) if first else minimum
        )
        if second:
            return self.ssd, second
        return (self.dram, first) if first else None

    def _segments(self, entry):
        yield entry.frame, (), self.frame_bytes
        for i in range(0, len(entry.pages), GROUP):
            pages = entry.pages[i : i + GROUP]
            yield 0, pages, len(pages) * self.page_bytes

    def _copy(self, restore, data, segment):
        frame, pages, size = segment
        with memoryview(data)[:size] as view:
            checksum = self.native.transfer_prefix(restore, frame, pages, view)
        self.progress = time.monotonic()
        return checksum

    def _window(self, size, slot=0):
        # O_DIRECT needs aligned buffers and lengths. Each slot has one owner.
        n = aligned(size)
        buf = self.windows[slot]
        if buf is None or len(buf) < n:
            if buf is not None:
                self.window_bytes -= len(buf)
                buf.close()
                self.windows[slot] = None
            if self.dram.available() < n:
                raise MemoryError("insufficient SSD staging memory")
            buf = self.windows[slot] = _buffer(n)
            self.window_bytes += n
        if size < n:
            buf[size:n] = bytes(n - size)
        return memoryview(buf)[:n]

    def _read(self, item, entry):
        # One outstanding direct read. Loading chunk i into HBM overlaps
        # reading i+1, with no full-length host copy, even at 128K.
        segments = list(self._segments(entry))

        def read(i, offset):
            with self._window(segments[i][2], i % 2) as buf:
                if os.preadv(item.file.fileno(), [buf], offset) != len(buf):
                    raise OSError("short SSD read")
                return offset + len(buf)

        with ThreadPoolExecutor(1) as reader:
            pending = reader.submit(read, 0, 0)
            for i, segment in enumerate(segments):
                offset = pending.result()
                if i + 1 < len(segments):
                    pending = reader.submit(read, i + 1, offset)
                if self._copy(True, self.windows[i % 2], segment) != item.chunks[i][1]:
                    raise OSError("damaged SSD prefix")

    def _space(self, tier, size, protected):
        if size > tier.capacity:
            return False
        if tier is self.ssd:
            self.file_limit = min(self.file_ceiling, ssd_file_limit(len(tier.records)))
        while tier.used + size > tier.capacity or (
            tier is self.ssd and len(tier.records) >= self.file_limit
        ):
            old = next((r for r in tier.records.values() if r is not protected), None)
            if old is None:
                return False
            if tier is self.ssd and len(tier.records) >= self.file_limit:
                tier.count("fd_evictions")
            tier.pop(old)
            tier.count("evictions")
            if tier is self.dram and self.ssd.capacity:
                self._write(old, protected)
            old.close()
        return size <= tier.available() - tier.reserve

    def _write(self, old, protected):
        """Write a complete DRAM record or stream directly from the device."""
        tier = self.ssd
        if not tier.capacity:
            return False
        if tier.touch(old):
            tier.count("writes_avoided")
            return True
        started = time.monotonic_ns()
        size = old.size if isinstance(old, Record) else self.cost(len(old.pages))
        item = Record(old.scope, old.key, old.following, size, [])
        try:
            if not self._space(tier, size, protected):
                return False
            item.file = tempfile.TemporaryFile(dir=self.directory, buffering=0)
            fd = item.file.fileno()
            if hasattr(os, "O_DIRECT"):
                flags = fcntl.fcntl(fd, fcntl.F_GETFL)
                fcntl.fcntl(fd, fcntl.F_SETFL, flags | os.O_DIRECT)
            offset = 0

            def write(buf, checksum):
                nonlocal offset
                if os.pwrite(fd, buf, offset) != len(buf):
                    raise OSError("short KV pool write")
                item.chunks.append((None, checksum))
                offset += len(buf)
                self.progress = time.monotonic()

            if isinstance(old, Record):
                for part, checksum in old.chunks:
                    write(part, checksum)
            else:
                for segment in self._segments(old):
                    with self._window(segment[2]) as part:
                        write(part, self._copy(False, part, segment))
            if offset != size:
                raise OSError("wrong KV pool record size")
            tier.add(item)
            return True
        except (OSError, MemoryError):
            tier.count("errors")
            item.close()
            return False
        finally:
            tier.count("store_us", (time.monotonic_ns() - started) // 1000)

    def _save(self, entry, protected=None, *, ahead=False):
        if self.dram.touch(entry):
            return
        size = self.cost(len(entry.pages))
        tier = self.dram
        started = None
        item = Record(entry.scope, entry.key, entry.following, size, [])
        try:
            if self._space(tier, size, protected):
                started = time.monotonic_ns()
                for segment in self._segments(entry):
                    if ahead and self.cancel_backup:
                        item.close()
                        return
                    part = _buffer(segment[2])
                    checksum = self._copy(False, part, segment)
                    item.chunks.append((part, checksum))
                tier.add(item)
                return
        except (OSError, MemoryError):
            tier.count("errors")
            item.close()
        finally:
            if started is not None:
                tier.count("store_us", (time.monotonic_ns() - started) // 1000)
        if not ahead and not self._write(entry, protected):
            self.counters["kv_pool_skips"] += 1

    def _restore(self, tier, item, entry):
        started = time.monotonic_ns()
        keep = False
        try:
            if tier is self.ssd:
                self._read(item, entry)
            else:
                for segment, (chunk, checksum) in zip(
                    self._segments(entry), item.chunks, strict=True
                ):
                    if self._copy(True, chunk, segment) != checksum:
                        raise OSError("damaged DRAM prefix")
            tier.count("hits")
            tier.count("hit_tokens", len(entry.pages) * PAGE)
            tier.count("loaded_bytes", item.size)
            # SSD data is immutable. Retain a verified backing copy until
            # eviction to avoid rewriting it on every HBM/DRAM round trip.
            keep = tier is self.ssd
            return True
        except (OSError, MemoryError):
            tier.count("errors")
            return False
        finally:
            if keep:
                tier.records.move_to_end(id(item))
            else:
                tier.pop(item)
                item.close()
            tier.count("load_us", (time.monotonic_ns() - started) // 1000)

    def exchange(self):
        # A promotion writes only into its private reservation. Any victim
        # sharing those addresses must be exported first. The rest can wait
        # for the suffix prefill, which usually hides the device-to-host copy.
        if self.load:
            tier, protected, dest = self.load
            pages = set(dest.pages)
            deferred = []
            for e in self.retired:
                if e.frame == dest.frame or not pages.isdisjoint(e.pages):
                    self._save(e, protected)
                else:
                    deferred.append(e)
            self.retired = deferred
            return self._restore(tier, protected, dest)
        for e in self.retired:
            self._save(e)
        self.retired.clear()

    def back_up(self, entries):
        # Decoding only appends after a committed prefix. Back it up in spare
        # DRAM while it is still hot. Never displace another record or write
        # to disk speculatively.
        try:
            for e in reversed(entries):
                if self.cancel_backup:
                    break
                if self.dram.used + self.cost(len(e.pages)) <= self.dram.capacity:
                    self._save(e, ahead=True)
        finally:
            self.backing = 0

    def can_overlap(self, step, writable):
        # Future steady decode steps can only append to active tails.
        return step is not None and all(
            e.frame != step.preserve and all(p not in writable for p in e.pages)
            for e in self.retired
        )

    def detach(self):
        self.retired.clear()
        self.load = None
        items = self.dram.detach() + self.ssd.detach()
        items.extend(window for window in self.windows if window is not None)
        self.windows = [None, None]
        self.window_bytes = 0
        return items

    @staticmethod
    def close(items):
        for item in items:
            item.close()

    def metrics(self):
        yield from self.dram.metrics()
        yield from self.ssd.metrics()
        yield f"engine:kv_pool_ssd_file_limit {self.file_limit}"
        yield f"engine:kv_pool_ssd_fd_evictions_total {self.counters['kv_pool_ssd_fd_evictions']}"
        yield f"engine:kv_pool_ssd_writes_avoided_total {self.counters['kv_pool_ssd_writes_avoided']}"
        for key in ("skips", "serial", "overlap"):
            yield f"engine:kv_pool_{key}_total {self.counters['kv_pool_' + key]}"
        yield f"engine:kv_pool_io_buffer_bytes {self.window_bytes}"
        yield f"engine:kv_pool_pending_stores {len(self.retired) + self.backing}"
        yield f"engine:kv_pool_dram_writes_avoided_total {self.counters['kv_pool_dram_writes_avoided']}"
