"""Narrow C ABI. The controller never imports PyTorch, Triton or vLLM."""

import ctypes as ct
import hashlib
import json
import os
import time
from array import array

from qweninfer.config import LIB_DIR, OPS_DIR
from qweninfer.config import ROOT as ROOT

from .controls import Rule, prepare_rules
from .scheduler import (
    CHUNK,
    PAGE,
    SLOTS,
    TOKEN_COUNT,
    WIDTH,
    Queue,
    Request,
    Step,
    policy_snapshot,
)

TABLE = 1040
VOCAB = 248320
I = ct.c_int


class DramSpan(ct.Structure):
    _fields_ = [
        ("data", ct.c_void_p),
        ("size", ct.c_size_t),
        ("expected", ct.c_ubyte * 64),
    ]


class Draw(ct.Structure):
    _fields_ = [
        ("temperature", ct.c_double),
        ("top_p", ct.c_double),
        ("seed", ct.c_uint64),
        ("k", I),
        ("position", I),
    ]


class Input(ct.Structure):
    _fields_ = (
        [(name, I) for name in ("b", "width", "prefill", "draft")]
        + [
            (name, I * SLOTS)
            for name in (
                "slots",
                "start",
                "delta",
                "lengths",
                "past",
                "next",
                "count",
            )
        ]
        + [
            (name, I)
            for name in (
                "prompt_len",
                "restore",
                "preserve",
                "cut",
                "fork_page",
                "fork_loc",
            )
        ]
        + [("ids", I * CHUNK), ("draws", Draw * SLOTS)]
    )


def prepare(step):
    inp = Input(len(step.rows), step.width, step.prefill, step.source or step.speculate)
    admitted = None
    inp.count[0] = step.regular
    pos = SLOTS
    for i, (r, width) in enumerate(zip(step.rows, step.lengths(), strict=True)):
        inp.slots[i], inp.start[i] = r.slot, r.done
        if r.sampling is not None:
            opt = r.sampling
            inp.draws[i] = Draw(
                opt.temperature, opt.top_p, opt.seed, opt.top_k, len(r.out)
            )
        if r.media is not None and not step.prefill:
            inp.delta[i] = r.media.delta
        if step.prefill:
            end = r.done + step.width
            inp.preserve, inp.cut = step.preserve, step.cut
            # The original prompt determines prefill arithmetic, including on a hit.
            inp.prompt_len = len(r.prompt) if r.key else 0
            inp.past[i] = min(end, len(r.prompt) - 1) if r.key else len(r.prompt) - 1
            if r.restore:
                inp.restore = r.restore.frame
                if r.fork:
                    inp.fork_page = r.restore.pages[-1] + 1
                    inp.fork_loc = (r.pages[r.done // PAGE - 1] + 1) * PAGE - 1
            if not 0 < step.width <= CHUNK or end > len(r.prompt):
                raise RuntimeError("invalid prefill extent")
            # PrefixCache has already built an immutable packed copy.
            if r.key:
                packed = r.key[4 * r.done : 4 * end]
            else:
                packed = array("I", r.prompt[r.done : end]).tobytes()
            if len(packed) != step.width * ct.sizeof(I):
                raise RuntimeError("incomplete prompt slice")
            ct.memmove(inp.ids, packed, len(packed))
            inp.next[i] = r.prompt[end] if end < len(r.prompt) else -1
            if not r.uploaded:
                admitted = (I * TABLE)(*r.pages)
        else:
            if len(r.pages) > r.uploaded:
                if len(r.pages) != r.uploaded + 1:
                    raise RuntimeError("expected at most one new page per decode")
                inp.lengths[i] = len(r.pages)
                inp.next[i] = r.pages[-1]
            inp.ids[i] = r.out[-1]
            if step.proposals:
                seq = step.proposals[i]
                if seq:
                    inp.ids[pos : pos + width] = (r.out[-1],) + seq[: width - 1]
                else:
                    inp.ids[pos] = -1
                pos += width
    return inp, admitted


class Runtime:
    def __init__(self, args):
        self.args = args
        self.initialized = False
        self.lib = ct.CDLL(str(LIB_DIR / "core.so"), mode=ct.RTLD_GLOBAL)
        self.lib.initialize.argtypes = [ct.c_char_p] * 4 + [I, I, I]
        self.lib.state_sizes.argtypes = [ct.POINTER(ct.c_size_t)]
        self.lib.state_sizes.restype = None
        self.lib.prefix_layout.argtypes = [ct.POINTER(ct.c_size_t)]
        self.lib.prefix_layout.restype = None
        self.lib.transfer_prefix.argtypes = [
            I,
            I,
            ct.POINTER(I),
            I,
            ct.c_void_p,
            ct.c_size_t,
            ct.POINTER(ct.c_uint32),
        ]
        self.lib.transfer_prefix.restype = I
        self.lib.restore_dram.argtypes = [
            I, ct.POINTER(I), I, ct.POINTER(DramSpan), I, ct.POINTER(ct.c_uint64)
        ]
        self.lib.restore_dram.restype = I
        self.lib.execute.argtypes = [
            ct.POINTER(Input),
            ct.POINTER(I),
            ct.POINTER(I),
            ct.POINTER(ct.c_uint16),
            ct.c_void_p,
        ]
        self.lib.execute.restype = I
        self.lib.execute_controlled.argtypes = [
            *self.lib.execute.argtypes,
            ct.POINTER(Rule),
        ]
        self.lib.execute_controlled.restype = I
        self.lib.shutdown_engine.restype = None
        self.lib.watch_failures.argtypes = [I]
        self.lib.watch_failures.restype = None
        self.lib.replace_plan.argtypes = [ct.c_char_p]
        self.lib.encode_image.argtypes = [ct.c_void_p]
        self.lib.encode_image.restype = None
        self.position_table = None
        self.revision = None
        self.ref = None

    def prefix_layout(self):
        sizes = (ct.c_size_t * 2)()
        self.lib.prefix_layout(sizes)
        if not sizes[0]:
            raise RuntimeError("KV pool requires ARMv8 CRC32 instructions")
        return tuple(sizes)

    def transfer_prefix(self, restore, frame, pages, data):
        ids = (I * len(pages))(*pages)
        address = ct.addressof(ct.c_char.from_buffer(data))
        checks = (ct.c_uint32 * 16)()
        if self.lib.transfer_prefix(
            restore, frame, ids, len(ids), address, len(data), checks
        ):
            raise RuntimeError("invalid native prefix transfer")
        return bytes(checks)

    def restore_dram(self, frame, pages, chunks):
        ids = (I * len(pages))(*pages)
        spans = (DramSpan * len(chunks))()
        for span, (data, checksum) in zip(spans, chunks, strict=True):
            span.data = ct.addressof(ct.c_char.from_buffer(data))
            span.size = len(data)
            if len(checksum) != len(span.expected):
                raise OSError("invalid DRAM checksum length")
            span.expected[:] = checksum
        elapsed = ct.c_uint64()
        status = self.lib.restore_dram(
            frame, ids, len(ids), spans, len(spans), ct.byref(elapsed)
        )
        if status:
            raise OSError("invalid DRAM snapshot" if status < 0 else "damaged DRAM prefix")
        return elapsed.value

    def watch_failures(self, fd):
        self.lib.watch_failures(fd)

    def snapshot(self):
        # Load a unique immutable file per revision to avoid dlopen returning old code.
        source = self.args.plan.read_bytes()
        digest = hashlib.sha256(source).hexdigest()
        path = self.args.cache / "plans" / (digest + ".so")
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            tmp = path.with_suffix(".tmp")
            tmp.write_bytes(source)
            tmp.replace(path)
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise RuntimeError("plan digest mismatch")
        return digest, os.fsencode(path)

    def start(self):
        a = self.args
        info = json.loads((a.cache / "images/manifest.json").read_bytes())
        if info["layout"] != 1 or info["tp"] != 4:
            raise ValueError("unsupported image layout")
        for f, sha in info["model"].items():
            if hashlib.sha256((a.model / f).read_bytes()).hexdigest() != sha:
                raise ValueError(f"model mismatch for {f}")
        for i, n in enumerate(info["sizes"]):
            if (a.cache / f"images/{i}.bin").stat().st_size != n:
                raise ValueError("incomplete weight image")
        self.revision, path = self.snapshot()
        frames = getattr(a, "prefix_checkpoints", 0)
        # A spare destination lets the next prefill run while its victim is
        # being copied. It does not increase the number of reusable prefixes.
        if (
            frames
            and (getattr(a, "single_tenant", False) or getattr(a, "tenant_keys", None))
            and (getattr(a, "dram_mib", 0) or getattr(a, "ssd_mib", 0))
        ):
            frames += 1
        if self.lib.initialize(
            os.fsencode(a.cache / "images"),
            os.fsencode(a.cache / "obj"),
            path,
            os.fsencode(OPS_DIR / "lib/w8.so"),
            a.pages,
            not a.eager,
            frames,
        ):
            raise RuntimeError("native setup failed")
        self.initialized = True
        sizes = (ct.c_size_t * 4)()
        self.lib.state_sizes(sizes)
        self.sizes = dict(
            zip(
                ("linear_state", "convolution", "prefix_frames", "arena"),
                sizes,
                strict=True,
            )
        )
        # Keep the loaded policy stable across plan comparisons and rollbacks.
        _, self.probe_policy = policy_snapshot(getattr(a, "chunk", CHUNK), a.width)
        self.ref = self.probe()
        if (
            getattr(a, "prime", False)
            and not a.eager
            and getattr(self.probe_policy, "lookup", None)
        ):
            self.prime()
        print("ready", self.revision[:12], "probe", self.ref, flush=True)

    def run(self, step):
        inp, pages = prepare(step)
        result = (I * (WIDTH * SLOTS + 2 * SLOTS))()
        ct.memset(result, 0x80, ct.sizeof(result))
        logits = (ct.c_uint16 * VOCAB)() if step.rows[0].logprobs else None
        media = None
        r = step.rows[0]
        if step.prefill and r.media is not None:
            media = r.media.view(r.done, r.done + step.width, self)
        picture = ct.byref(media) if media is not None else None
        rules = None
        if step.controlled:
            rules = prepare_rules(step)
            status = self.lib.execute_controlled(
                ct.byref(inp), pages, result, logits, picture, rules
            )
        else:
            status = self.lib.execute(ct.byref(inp), pages, result, logits, picture)
        if status:
            raise RuntimeError("native verification failed or disagreed with replay")
        if step.speculate and (not step.prefill or (inp.next[0] < 0 and r.limit > 1)):
            for i, r in enumerate(step.rows):
                hint = result[WIDTH * SLOTS + i]
                if not 0 <= hint < TOKEN_COUNT:
                    raise RuntimeError("invalid draft preview")
                r.hint = hint
        if media is not None and r.done + step.width == len(r.prompt):
            r.media.images.clear()
        if step.prefill:
            if inp.next[0] >= 0:
                return [[]], None
            if rules is not None and rules[0].failed:
                return [[TOKEN_COUNT]], None
            return [[result[0]]], logits
        values, start = [], 0
        for width in step.lengths():
            row = result[start : start + width]
            padded = row.count(-1)
            if padded:
                if padded == width or row.index(-1) != width - padded:
                    raise RuntimeError("invalid verification padding")
                del row[width - padded :]
            if min(row) < 0:
                raise RuntimeError("invalid verification status")
            if rules is not None and any(
                rules[start + j].failed for j in range(len(row))
            ):
                row = [TOKEN_COUNT]
            values.append(row)
            start += width
        return values, logits

    def probe(self):
        sched = Queue(self.args.pages, self.args.width)
        r = Request(
            [
                248045,
                846,
                198,
                17,
                10,
                17,
                28,
                248046,
                198,
                248045,
                74455,
                198,
                248068,
                271,
                248069,
                271,
            ],
            8,
            ignore_eos=True,
        )
        sched.select = self.probe_policy
        sched.pending.append(r)
        while step := sched.schedule():
            tokens, _ = self.run(step)
            list(sched.commit(step, tokens))
        if len(r.out) != r.limit:
            raise RuntimeError("token outside tokenizer vocabulary")
        if self.args.width < 16:
            return r.out
        # Force mixed routing over a page boundary, including a deliberate bad proposal.
        pair = Queue(self.args.pages, self.args.width)
        pair.select = lambda remaining, accepted, due, chunk, width: (
            "prefill",
            min(chunk, remaining),
        )
        u, v = (Request([17] * n + r.prompt, 64, True) for n in (110, 239))
        pair.pending.extend([u, v])
        for _ in range(2):
            step = pair.schedule()
            tokens, _ = self.run(step)
            list(pair.commit(step, tokens))
        for order in ((u, v), (v, u), (u, v)):
            step = Step(
                order,
                False,
                self.args.width,
                True,
                7,
                ((), (0,) * (self.args.width - 1)),
                1,
            )
            tokens, _ = self.run(step)
            if (
                not all(tokens)
                or any(tokens[1][:-1])
                or any(finish == "error" for _, _, finish in pair.commit(step, tokens))
            ):
                raise RuntimeError("invalid mixed-width correction")
        return r.out + u.out[:4] + v.out[:4]

    def prime(self):
        start = time.monotonic()
        # Warm both actual attention layouts, including large regular batches.
        shapes = self._prime_shapes(SLOTS, 0) + self._prime_shapes(4, 4096)
        print(
            f"prepared {shapes} decode graphs in {time.monotonic() - start:.3f}s",
            flush=True,
        )

    def _prime_shapes(self, size, history):
        q = Queue(self.args.pages, self.args.width)
        q.select = lambda remaining, *_: (
            ("prefill", remaining) if remaining else ("decode", self.args.width)
        )
        items = [
            Request(
                [17] * history
                + [
                    248045,
                    846,
                    198,
                    17 + i % 10,
                    10,
                    17,
                    28,
                    248046,
                    198,
                    248045,
                    74455,
                    198,
                    248068,
                    271,
                    248069,
                    271,
                ],
                2048,
                True,
            )
            for i in range(size)
        ]
        q.pending.extend(items)

        def apply(step):
            tokens, _ = self.run(step)
            if any(end == "error" for _, _, end in q.commit(step, tokens)):
                raise RuntimeError("shape check failed")

        for _ in items:
            apply(q.schedule())
        _, mixed, full = self.probe_policy.lookup
        shapes = 0
        for b in range(1, size + 1):
            rows = tuple(items[:b])
            _, base = self.probe_policy(
                0, (1,) * b, True, self.args.chunk, self.args.width
            )
            grouped = getattr(self.probe_policy, "group_limit", 0)
            if b <= grouped:
                counts = range(b + 1)
            elif b <= 2 * grouped and getattr(self.probe_policy, "quota", None):
                counts = (0, b // 4)
            else:
                counts = (0,)
            for copies in counts:
                ordinary = b - copies
                if b > grouped and copies:
                    base, width = self.probe_policy.quota
                else:
                    width = full if copies == b else (mixed if copies else base)
                offered = ((),) * ordinary + ((0,) * (width - 1),) * copies
                draft = 2 if not ordinary else base
                step = Step(
                    rows, False, width, True, draft, offered, ordinary if copies else 0
                )
                q.schedule()
                apply(step)
                shapes += 1
        return shapes

    def reload(self):
        t = time.monotonic()
        try:
            digest, path = self.snapshot()
        except (OSError, RuntimeError) as exc:
            print("cannot stage plan", str(exc), flush=True)
            return False
        if digest == self.revision:
            return True
        if self.lib.replace_plan(path):
            return False
        try:
            probe = self.probe()
        except (ValueError, RuntimeError, IndexError) as exc:
            print("probe failed", str(exc), flush=True)
            probe = None
        if probe != self.ref:
            if self.lib.replace_plan(None) or self.probe() != self.ref:
                raise RuntimeError("failed to restore original plan")
            print(
                "probe rejected, restored",
                self.revision[:12],
                time.monotonic() - t,
                flush=True,
            )
            return False
        self.revision = digest
        print("updated", digest[:12], time.monotonic() - t, flush=True)
        return True

    def close(self):
        if self.initialized:
            self.initialized = False
            self.lib.shutdown_engine()
