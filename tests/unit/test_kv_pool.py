"""Real scheduler, anonymous files and a byte-addressable fake device."""

import asyncio
import errno
import hashlib
import os
import random
import tempfile
import threading
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from aiohttp.test_utils import TestClient, TestServer

from qweninfer.api.server import Service
from qweninfer.cache.pool import PrefixPool
from qweninfer.engine.scheduler import PAGE, Queue, Request
from qweninfer.models.qwen38.frontend import Frontend

BLOCK = 4096
SIZE = 5 * BLOCK  # three pages and one padded checkpoint


class Device:
    revision = "test"

    def __init__(self):
        self.frames = {}
        self.pages = {}

    def prefix_layout(self):
        return BLOCK, BLOCK + 128

    def transfer_prefix(self, restore, frame, pages, data):
        if frame:
            assert not pages and len(data) == BLOCK + 128
            if restore:
                self.frames[frame] = bytes(data)
            else:
                data[:] = self.frames[frame]
        else:
            assert pages and len(data) == len(pages) * BLOCK
            for i, p in enumerate(pages):
                view = data[i * BLOCK : (i + 1) * BLOCK]
                if restore:
                    self.pages[p] = bytes(view)
                else:
                    view[:] = self.pages[p]
        return hashlib.sha256(data).digest()

    def restore_dram(self, frame, pages, chunks):
        at = 0
        for i, (buf, checksum) in enumerate(chunks):
            size = len(buf) if i else BLOCK + 128
            n = size // BLOCK if i else 0
            with memoryview(buf)[:size] as data:
                got = self.transfer_prefix(True,0 if i else frame, pages[at:at+n], data)
            if got != checksum:
                raise OSError("damaged DRAM prefix")
            at += n
        assert at == len(pages)
        return 1

    def run(self, step):
        if step.prefill:
            r = step.rows[0]
            key = hashlib.sha256(repr(r.scope).encode()).digest()

            def stamp(i):
                return (
                    hashlib.sha256(
                        key + r.key[i * 4 * PAGE : (i + 1) * 4 * PAGE]
                    ).digest()
                    * 128
                )

            if r.restore:
                assert self.frames[r.restore.frame] == stamp(0) + r.restore.key[-128:]
                for i, p in enumerate(r.restore.pages):
                    assert self.pages[p] == stamp(i), (i, p)
            if step.preserve:
                end = (r.done + step.cut) // PAGE
                for i, p in enumerate(r.pages[:end]):
                    self.pages[p] = stamp(i)
                self.frames[step.preserve] = (
                    stamp(0) + r.key[end * 4 * PAGE - 128 : end * 4 * PAGE]
                )
        return [[71] for _ in step.rows], None


class PoolTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dir = Path(temp.name)
        self.q = Queue(1025, 8, prefix_slots=1)
        self.native = Device()
        self.pool = PrefixPool(
            self.native,
            self.q.counters,
            (SIZE, 0),
            (2 * SIZE, 0),
            self.dir,
            memory=lambda: 100 * SIZE,
        )
        self.q.prefix.pool = self.pool
        self.addCleanup(self.q.prefix.clear)

    def check(self):
        q = self.q
        owners = Counter(p for r in q.active.values() for p in r.pages)
        self.assertEqual(q.prefix.live, owners)
        for e in q.prefix.entries.values():
            self.assertLessEqual(e.frame, q.prefix.capacity + 1)
            owners.update(e.pages)
        self.assertEqual(len(q.free), len(set(q.free)))
        self.assertEqual(set(q.free), set(range(q.pages)) - owners.keys())
        self.assertEqual(q.prefix.refs, [owners[p] for p in range(q.pages)])
        for tier in self.pool.dram, self.pool.ssd:
            self.assertLessEqual(tier.used, tier.capacity)
            self.assertEqual(tier.used, sum(r.size for r in tier.records.values()))
            self.assertEqual(len(tier.records), sum(map(len, tier.index.values())))

    def drain(self):
        q = self.q
        for _ in range(10000):
            step = q.schedule()
            if self.pool.load:
                self.assertIsNone(step)
                q.prefix.finish_promotion(self.pool.exchange())
                self.check()
                continue
            if self.pool.retired:
                self.pool.exchange()
            if step is None:
                self.assertFalse(q.pending or q.active)
                self.check()
                return
            ids, _ = self.native.run(step)
            list(q.commit(step, ids))
        self.fail("queue stopped progressing")

    def submit(self, tag, n=3, tail=10, **kw):
        r = Request([tag] * (PAGE * n) + [tail], 1, **kw)
        self.q.pending.append(r)
        self.drain()
        return r.cached

    def test_swap_eviction_and_clear(self):
        self.assertEqual([self.submit(i) for i in (1, 2, 1, 3, 2)], [0, 0, 384, 0, 384])
        self.assertEqual(self.q.counters["kv_pool_dram_hits"], 1)
        self.assertEqual(self.q.counters["kv_pool_ssd_hits"], 1)
        self.assertEqual(self.q.counters["prefill_tokens"], 3 * 385 + 2)
        for i in range(4, 9):
            self.assertEqual(self.submit(i), 0)
        self.assertGreater(self.q.counters["kv_pool_ssd_evictions"], 0)
        self.assertEqual(self.submit(4), 0)
        files = [i.file for i in self.pool.ssd.records.values()]
        self.assertTrue(files)
        self.assertFalse(list(self.dir.iterdir()))
        self.q.prefix.clear()
        self.assertTrue(all(f.closed for f in files))
        self.assertEqual(
            (self.pool.dram.used, self.pool.ssd.used, self.pool.window_bytes), (0, 0, 0)
        )
        self.check()
        self.assertEqual(self.submit(8), 0)

    def test_verified_dram_is_retained_not_duplicated(self):
        self.pool.dram.capacity = 2 * SIZE
        self.pool.ssd.capacity = 0
        self.assertEqual(
            [self.submit(i) for i in (1,2,1,2,1,2)], [0,0,384,384,384,384]
        )
        self.assertEqual(self.pool.dram.used,2*SIZE)
        self.assertEqual(self.q.counters["kv_pool_dram_stores"],2)
        self.assertEqual(self.q.counters["kv_pool_dram_copy_us"],4)
        self.assertEqual(self.q.counters["kv_pool_dram_writes_avoided"],3)
        self.assertIn("engine:kv_pool_dram_copy_us_total 4",self.q.metrics())
        buffers=[buf for r in self.pool.dram.records.values() for buf,_ in r.chunks]
        self.assertTrue(all(not b.closed for b in buffers))
        self.submit(3)
        self.submit(4)
        self.assertEqual(self.submit(1),0)
        self.assertGreater(self.q.counters["kv_pool_dram_evictions"],0)
        self.q.prefix.clear()
        self.assertTrue(all(b.closed for b in buffers))

    def test_dram_rechecks_every_read_of_a_retained_entry(self):
        self.pool.dram.capacity=2*self.pool.cost(35)
        self.submit(1,35)
        self.submit(2,35)
        self.assertEqual(self.submit(1,35),35*PAGE)
        self.assertEqual(self.submit(2,35),35*PAGE)
        oldest=next(iter(self.pool.dram.records.values()))
        buf,digest=oldest.chunks[-1]
        oldest.chunks[-1]=(buf,digest[:-1]+bytes([digest[-1]^1]))
        self.assertEqual(self.submit(1,35),0)
        self.assertEqual(self.q.counters["kv_pool_dram_errors"],1)
        self.assertTrue(buf.closed)
        self.assertEqual(self.submit(1,35),35*PAGE)

    def test_ssd_lru_keeps_verified_backing_and_avoids_rewrites(self):
        self.pool.dram.capacity = 0
        self.assertEqual(
            [self.submit(i) for i in (1, 2, 1, 2, 1, 2)], [0, 0, 384, 384, 384, 384]
        )
        self.assertEqual(self.q.counters["kv_pool_ssd_stores"], 2)
        self.assertEqual(self.q.counters["kv_pool_ssd_writes_avoided"], 3)
        self.assertEqual(self.pool.ssd.used, 2 * SIZE)
        self.submit(3)
        self.submit(4)
        self.assertEqual(self.submit(1), 0)

    def test_descriptor_pressure_evicts_before_open(self):
        self.pool.dram.capacity = 0
        self.pool.ssd.capacity = 32 * SIZE
        self.pool.file_ceiling = 2
        for i in range(5):
            self.submit(10 + i)
        self.assertEqual(len(self.pool.ssd.records), 2)
        self.assertEqual(self.q.counters["kv_pool_ssd_fd_evictions"], 2)
        with patch("qweninfer.cache.pool.ssd_file_limit", return_value=1):
            self.submit(15)
            self.assertEqual(len(self.pool.ssd.records), 1)
            self.assertEqual(self.pool.file_limit, 1)
        with (
            patch("qweninfer.cache.pool.ssd_file_limit", return_value=0),
            patch(
                "tempfile.TemporaryFile", side_effect=AssertionError("no FD available")
            ),
        ):
            self.submit(16)
        self.assertEqual(self.pool.ssd.used, 0)
        self.assertEqual(self.q.counters["kv_pool_skips"], 1)
        self.assertEqual(self.submit(15), 0)
        self.assertEqual(self.pool.file_limit, 2)

    def test_single_tier_swap_and_oversized(self):
        for x, y in ((0, SIZE), (SIZE, 0)):
            self.q.prefix.clear()
            self.pool.dram.capacity = x
            self.pool.ssd.capacity = y
            self.assertEqual([self.submit(i) for i in (1, 2, 1, 2)], [0, 0, 384, 384])
        self.q.prefix.clear()
        self.assertEqual([self.submit(i, 4) for i in (1, 2, 1)], [0, 0, 0])
        self.assertEqual(self.q.counters["kv_pool_skips"], 2)

    def test_longest_prefix_and_branch(self):
        # A longer SSD match must beat a shorter HBM or DRAM match.
        self.submit(1, 3)
        self.submit(1, 2)
        self.submit(2)
        self.assertEqual(self.submit(1, 3, tail=11), 384)
        self.assertEqual(self.q.counters["kv_pool_ssd_hits"], 1)
        self.assertEqual(self.q.counters["prefix_forks"], 1)
        self.assertEqual(self.submit(1, 2), 256)

    def test_scope_tokens_and_media(self):
        a = SimpleNamespace(identity=lambda: (b"a",))
        b = SimpleNamespace(identity=lambda: (b"b",))
        opts = {"namespace": ("tenant", "u"), "media": a, "cache_salt": "s"}
        for changes in (
            {"namespace": ("other", "u")},
            {"namespace": ("tenant", "other")},
            {"media": b},
            {"cache_salt": "x"},
            {"namespace": None},
        ):
            self.q.prefix.clear()
            self.submit(8, **opts)
            self.submit(1)
            self.assertEqual(self.submit(8, **(opts | changes)), 0)
            self.assertEqual(self.submit(8, **opts), 384)
        self.q.prefix.clear()
        self.submit(7)
        self.submit(4)
        changed = Request([7] * 383 + [9, 10], 1)
        self.q.pending.append(changed)
        self.drain()
        self.assertEqual(changed.cached, 0)

    def test_pending_and_pinned_not_offloaded(self):
        r = Request([11] * 385, 1)
        self.q.pending.append(r)
        self.q.chunk = 128
        step = self.q.schedule()
        list(self.q.commit(step, [[71]]))
        self.assertTrue(self.q.prefix.evict())
        self.assertFalse(self.pool.retired)
        r.cancelled = True
        self.drain()
        self.q.chunk = 1024
        self.submit(5)
        r = Request([5] * 385, 1)
        self.q.pending.append(r)
        step = self.q.schedule()
        self.assertIsNotNone(r.restore)
        self.assertFalse(self.q.prefix.evict())
        list(self.q.commit(step, [[71]]))
        self.check()

    def test_host_corruption_and_short_io(self):
        self.submit(1)
        self.submit(2)
        entry = next(iter(self.pool.dram.records.values()))
        entry.chunks[-1][0][-1] ^= 1
        self.assertEqual(self.submit(1), 0)
        self.assertEqual(self.q.counters["kv_pool_dram_errors"], 1)
        self.q.prefix.clear()
        self.pool.dram.capacity = 0
        self.submit(1)
        self.submit(2)
        entry = next(iter(self.pool.ssd.records.values()))
        os.ftruncate(entry.file.fileno(), 2 * BLOCK)
        self.assertEqual(self.submit(1), 0)
        self.assertTrue(entry.file.closed)
        self.assertEqual(self.q.counters["kv_pool_ssd_errors"], 1)
        self.assertEqual(self.q.counters["kv_pool_ssd_hits"], 0)

    def test_storage_failures_and_available_floor(self):
        self.pool.dram.reserve = 99 * SIZE + 1
        self.submit(1)
        with patch("os.pwrite", side_effect=OSError(errno.ENOSPC, "full")):
            self.submit(2)
        with patch("os.pwrite", return_value=0):
            self.submit(1)
        self.assertEqual(self.q.counters["kv_pool_ssd_errors"], 2)
        self.assertEqual(self.pool.ssd.used + self.pool.dram.used, 0)
        self.pool.ssd.available = lambda: 0
        self.submit(2)
        self.assertEqual(self.q.counters["kv_pool_skips"], 3)
        self.pool.dram.reserve = 0
        self.pool.ssd.available = lambda: 3 * SIZE
        with patch("qweninfer.cache.pool._buffer", side_effect=MemoryError):
            self.submit(3)
        self.assertEqual(self.q.counters["kv_pool_dram_errors"], 1)
        self.assertEqual(self.submit(2), 0)
        self.assertEqual(self.submit(3), 384)

    def test_reserved_destination_is_private_until_fence(self):
        self.submit(1)
        self.submit(2)
        r = Request([1] * 385, 1)
        self.q.pending.append(r)
        self.assertIsNone(self.q.schedule())
        self.assertTrue(self.pool.load)
        self.assertIsNone(self.q.prefix.match(r))
        r.cancelled = True
        self.q.prefix.clear()
        self.drain()
        self.assertEqual(len(self.q.free), 1025)
        self.assertIsNone(self.pool.load)
        self.assertFalse(self.pool.retired)

    def test_fragmentation_and_pressure(self):
        self.q.prefix.capacity = 3
        self.pool.dram.capacity = 350 * BLOCK
        self.pool.ssd.capacity = 800 * BLOCK
        rng = random.Random(27)
        rng.shuffle(self.q.free)
        for i in range(18):
            for j in range(6):
                tag = rng.randrange(1, 6)
                r = Request([tag] * (PAGE * (130 + tag)) + [j], rng.randrange(1, 4))
                self.q.pending.append(r)
            self.drain()
        self.assertGreater(self.q.counters["kv_pool_ssd_hits"], 0)
        self.q.prefix.clear()
        self.check()

    def test_backing_uses_only_committed_pages_and_spare_dram(self):
        r = Request([21] * 385, 96)
        self.q.pending.append(r)
        step = self.q.schedule()
        self.assertEqual(self.q.writable_pages(), set(r.pages))
        self.assertFalse(self.q.backup_candidates(r))
        ids, _ = self.native.run(step)
        list(self.q.commit(step, ids))
        entries = self.q.backup_candidates(r)
        self.assertEqual(len(entries), 1)
        self.assertEqual(self.q.writable_pages(), set(r.pages[3:]))
        self.assertTrue(self.q.writable_pages().isdisjoint(entries[0].pages))
        self.pool.dram.capacity = SIZE - 1
        self.pool.back_up(entries)
        self.assertEqual((self.pool.dram.used, self.pool.ssd.used), (0, 0))
        self.pool.dram.capacity = SIZE
        self.pool.back_up(entries)
        self.assertEqual(self.pool.dram.used, SIZE)
        self.assertTrue(self.q.prefix.evict())
        self.assertFalse(self.pool.retired)
        self.assertEqual(self.q.counters["kv_pool_dram_writes_avoided"], 1)
        r.cancelled = True
        self.drain()
        self.assertEqual(self.submit(21), 384)

    def test_partial_backup_can_never_be_a_hit(self):
        self.submit(1)
        entry = next(iter(self.q.prefix.entries.values()))
        transfer = self.native.transfer_prefix

        def interrupt(*args):
            result = transfer(*args)
            self.pool.cancel_backup = True
            return result

        with patch.object(self.native, "transfer_prefix", side_effect=interrupt):
            self.pool.back_up((entry,))
        self.assertFalse(self.pool.dram.records or self.pool.ssd.records)
        self.assertEqual(self.q.counters["kv_pool_dram_stores"], 0)
        self.submit(2)
        self.assertEqual(self.submit(1), 384)

    def test_overlap_requires_disjoint_addresses(self):
        self.submit(1)
        self.q.prefix.evict()
        item = self.pool.retired[0]
        step = SimpleNamespace(preserve=item.frame)
        self.assertFalse(self.pool.can_overlap(step, {}))
        step.preserve = 0
        self.assertFalse(self.pool.can_overlap(step, {item.pages[-1]: 1}))
        self.assertTrue(self.pool.can_overlap(step, {}))
        self.assertFalse(self.pool.can_overlap(None, {}))


class AsyncPool(unittest.IsolatedAsyncioTestCase):
    """Exercise the real service fence, including cancellation while data is borrowed."""

    @classmethod
    def setUpClass(cls):
        cls.front = Frontend(Path(os.getenv("MODEL_DIR", "/model")))

    async def asyncSetUp(self):
        args = SimpleNamespace(
            pages=1025,
            width=4,
            chunk=1024,
            single_tenant=True,
            prefix_checkpoints=1,
            dram_mib=1,
            ssd_mib=0,
        )
        self.native = Device()
        with patch("qweninfer.cache.pool.available_memory", return_value=10 << 20):
            self.s = Service(args, self.native, self.front)
        self.pool = self.s.queue.prefix.pool
        self.client = TestClient(TestServer(self.s.app(), handler_cancellation=True))
        await self.client.start_server()
        self.task = asyncio.create_task(self.s.drive())
        self.resume = threading.Event()

    async def asyncTearDown(self):
        self.resume.set()
        await self.client.close()
        self.task.cancel()
        await asyncio.gather(self.task, return_exceptions=True)

    async def request(self, tag, n=1):
        response = await self.client.post(
            "/v1/completions", json={"prompt": [tag] * 385, "max_tokens": n}
        )
        data = await response.json()
        self.assertEqual(response.status, 200)
        return data["usage"]["prompt_tokens_details"]["cached_tokens"]

    def block_transfer(self, restore):
        started = asyncio.Event()
        loop = asyncio.get_running_loop()
        original = self.native.transfer_prefix

        def transfer(inbound, *args):
            if inbound == restore and not self.resume.is_set():
                loop.call_soon_threadsafe(started.set)
                if not self.resume.wait(5):
                    raise AssertionError("transfer deadlock")
            return original(inbound, *args)

        self.native.transfer_prefix = transfer
        return started

    async def test_spill_overlaps_decode_but_not_admission(self):
        self.assertEqual(await self.request(1), 0)
        started = self.block_transfer(False)
        resp = asyncio.create_task(self.request(2, 4))
        await asyncio.wait_for(started.wait(), 2)
        self.assertEqual(await asyncio.wait_for(resp, 2), 0)
        self.assertEqual((await self.client.get("/health")).status, 200)
        snapshot = await (await self.client.get("/metrics")).text()
        self.assertIn("engine:kv_pool_pending_stores 1", snapshot)
        third = asyncio.create_task(self.request(1))
        for _ in range(200):
            if self.s.queue.pending:
                break
            await asyncio.sleep(0.005)
        self.assertTrue(self.s.queue.pending)
        self.assertFalse(third.done())
        self.assertEqual((await self.client.post("/reset_prefix_cache")).status, 409)
        self.resume.set()
        self.assertEqual(await third, 384)
        self.assertEqual((await self.client.post("/reset_prefix_cache")).status, 200)
        self.assertEqual(self.pool.dram.used, 0)

    async def test_cancel_during_restore_then_reload(self):
        await self.request(1)
        await self.request(2)
        started = self.block_transfer(True)
        incoming = asyncio.create_task(self.request(1))
        await asyncio.wait_for(started.wait(), 2)
        self.assertIsNotNone(self.pool.load)
        self.assertEqual((await self.client.post("/reset_prefix_cache")).status, 409)
        incoming.cancel()
        await asyncio.gather(incoming, return_exceptions=True)
        self.native.reload = lambda: True
        self.s.reload()
        self.resume.set()
        for _ in range(200):
            if self.s.last_update:
                break
            await asyncio.sleep(0.005)
        self.assertTrue(self.s.last_update["ok"])
        self.assertEqual(len(self.s.queue.free), 1025)
        self.assertEqual(self.pool.dram.used, 0)
        self.assertEqual(await self.request(1), 0)

    async def test_reset_does_not_block_health_while_unmapping(self):
        await self.request(1)
        await self.request(2)
        started = asyncio.Event()
        loop = asyncio.get_running_loop()
        close = self.pool.close

        def release(items):
            loop.call_soon_threadsafe(started.set)
            if not self.resume.wait(5):
                raise AssertionError("blocked reset")
            close(items)

        with patch.object(self.pool, "close", side_effect=release):
            reset = asyncio.create_task(self.client.post("/reset_prefix_cache"))
            await asyncio.wait_for(started.wait(), 2)
            self.assertFalse(reset.done())
            self.assertFalse(self.s.queue.prefix.entries or self.pool.dram.records)
            self.assertEqual((await self.client.get("/health")).status, 200)
            self.resume.set()
            self.assertEqual((await reset).status, 200)

    async def test_new_request_interrupts_speculative_backup(self):
        started = self.block_transfer(False)
        first = asyncio.create_task(self.request(1, 128))
        await asyncio.wait_for(started.wait(), 2)
        second = asyncio.create_task(self.request(2))
        for _ in range(200):
            if self.pool.cancel_backup:
                break
            await asyncio.sleep(0.005)
        self.assertTrue(self.pool.cancel_backup)
        self.assertFalse(self.pool.dram.records)
        self.resume.set()
        self.assertEqual(await asyncio.gather(first, second), [0, 0])
        self.assertEqual(await self.request(1), 384)

    async def test_failure_waits_for_background_copy(self):
        await self.request(1)
        started = self.block_transfer(False)
        await self.request(2)
        await asyncio.wait_for(started.wait(), 2)
        self.s.fail()
        self.assertTrue(self.pool.retired)
        self.assertEqual((await self.client.get("/health")).status, 503)
        self.resume.set()
        await asyncio.wait_for(self.task, 2)
        for _ in range(200):
            if not self.pool.retired and self.s.spill is None:
                break
            await asyncio.sleep(0.005)
        self.assertFalse(self.pool.retired)
        self.assertEqual((len(self.s.queue.free), self.pool.dram.used), (1025, 0))
