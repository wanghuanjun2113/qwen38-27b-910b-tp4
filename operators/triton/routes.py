"""Device paths shared by graph replay and eager execution."""

import triton
import triton.language as tl


@triton.jit
def embedding(ID, WEIGHT, OUT, rank):
    t = tl.program_id(0)
    c = tl.program_id(1) * 1280 + tl.arange(0, 1280)
    idx = tl.load(ID + t) - 62080 * rank
    x = tl.load(WEIGHT + idx * 5120 + c, (idx >= 0) & (idx < 62080), 0.0)
    tl.store(OUT + t * 5120 + c, x)


@triton.jit
def sample_keys(LOGITS, KEYS, rank):
    # Monotone signed key: high bits sort the BF16 score, low bits break ties by ID.
    row, tile = tl.program_id(0), tl.program_id(1)
    i = tile * 2048 + tl.arange(0, 2048)
    at = row * 62080 + i
    x = tl.load(LOGITS + at, i < 62080, 0.0).to(tl.float32)
    raw = x.to(tl.int32, bitcast=True)
    raw = tl.where(x == 0.0, 0, raw)
    key = tl.where(raw < 0, raw ^ 0x7fff0000, raw) | (65535 - i)
    valid = (rank * 62080 + i < 248077) & (tl.abs(x) < float("inf"))
    tl.store(KEYS + at, tl.where(valid, key, -2147483647), i < 62080)


@triton.jit
def rank_max(LOGITS, PAIR, rank):
    # Sixteen independent tiles for each vocab shard.
    t, j = tl.program_id(0), tl.program_id(1)
    i = j * 3880 + tl.arange(0, 4096)
    x = tl.load(LOGITS + t * 62080 + i, i < (j + 1) * 3880, -float("inf")).to(
        tl.float32
    )
    a, k = tl.max(x, 0, return_indices=True)
    idx = (t * 2) * 16 + j
    tl.store(PAIR + idx, a)
    tl.store(PAIR + idx + 16, k + j * 3880 + rank * 62080)


@triton.jit
def select(PAIR, IDS, rows):
    row = tl.program_id(0)
    j = tl.arange(0, 64)
    idx = (j // 16 * rows + row) * 32 + j % 16
    scores = tl.load(PAIR + idx)
    best = tl.argmax(scores, 0)
    # Ties go to the first shard and the lowest ID.
    token = tl.load(PAIR + (best // 16 * rows + row) * 32 + best % 16 + 16)
    tl.store(IDS + row, token.to(tl.int32))


@triton.jit
def draft_pages(TABLE, START, OUT, table_size, keep):
    # Keep the start of the prompt and the most recent proposal context.
    # Neither the target model's block map nor the current write locations change.
    row = tl.program_id(0)
    pos = tl.load(START + row)
    skip = tl.maximum(pos // 128 - keep, 0)
    index = tl.arange(0, 256)
    src = tl.where(index < 2, index, index + skip)
    page = tl.load(TABLE + row * table_size + src, src < table_size, 0)
    tl.store(OUT + row * table_size + index, page)


@triton.jit
def route(SLOTS, START, DELTA, MAP, TABLE, LOC, POS, TRIG, width, table_size, offset):
    b, j = tl.program_id(0), tl.program_id(1)
    slot = tl.load(SLOTS + b)
    if j == 0:
        col = tl.arange(0, 4096)
        pages = tl.load(MAP + slot * table_size + col, col < table_size, 0)
        tl.store(TABLE + b * table_size + col, pages, col < table_size)
    d = tl.arange(0, 64)
    start = tl.load(START + b) + offset
    delta = tl.load(DELTA + b)
    row = b * width + j
    p = start + j
    page = tl.load(MAP + slot * table_size + p // 128)
    tl.store(LOC + row, page * 128 + p % 128)
    tl.store(TRIG + row * 64 + d, tl.load(POS + (p + delta) * 64 + d))


@triton.jit
def interleave(LEFT, RIGHT, JOINED):
    row = tl.program_id(0)
    d = tl.program_id(1) * 1280 + tl.arange(0, 1280)
    tl.store(JOINED + row * 10240 + d, tl.load(LEFT + row * 5120 + d))
    tl.store(JOINED + row * 10240 + 5120 + d, tl.load(RIGHT + row * 5120 + d))


@triton.jit
def take(X, IDX, Y, width):
    row = tl.program_id(0)
    d = tl.program_id(1) * 1280 + tl.arange(0, 1280)
    idx = tl.load(IDX + row)
    tl.store(Y + row * width + d, tl.load(X + idx * width + d))


@triton.jit
def token_at(RESULT, CONTEXT, STEP, idx, width):
    r = tl.program_id(0)
    token = tl.load(RESULT + r)
    tl.store(CONTEXT + r * width + idx, token)
    tl.store(STEP + r, token)


@triton.jit
def init_draft(SEED, DRAFT, SLOT, INPUT, FIRST, width):
    row = tl.program_id(0)
    seed = tl.load(SEED + row)
    tl.store(INPUT + row * width, seed)
    draft = tl.load(DRAFT + tl.load(SLOT + row))
    tl.store(INPUT + row * width + 1, draft)
    tl.store(FIRST + row, draft)


@triton.jit
def accept(ID, TARGET, OUT, CHOOSE, START, offset, boundary, WIDTH: tl.constexpr):
    row = tl.program_id(0)
    base = row * WIDTH
    # Do not commit across a change in attention reduction order. The next
    # seed is already valid and is verified using its own position's layout.
    start = tl.load(START + row)
    stop = tl.where(start < boundary, boundary - start, WIDTH)
    last = base
    for t in tl.static_range(WIDTH):
        prediction = tl.load(TARGET + base + t)
        tl.store(OUT + base + t, tl.where(last == base + t, prediction, -1))
        if t < WIDTH - 1:
            match = (tl.load(ID + base + t + 1) == prediction) & (last == base + t)
            last += tl.where(match & (t + 1 < stop), 1, 0)
    tl.store(CHOOSE + row, last + offset)


@triton.jit
def save_draft(ID, H, SLOT, DRAFT, HIDDEN, PREVIEW):
    row = tl.program_id(0)
    j = tl.program_id(1)
    cols = j * 1280 + tl.arange(0, 1280)
    slot = tl.load(SLOT + row)
    if j == 0:
        token = tl.load(ID + row)
        tl.store(DRAFT + slot, token)
        tl.store(PREVIEW + row, token)
    tl.store(HIDDEN + slot * 5120 + cols, tl.load(H + row * 5120 + cols))


@triton.jit
def shift(X, NEXT, Y, n):
    t = tl.program_id(0) * 128 + tl.arange(0, 128)
    old = tl.load(X + t + 1, t < n - 1, 0)
    tl.store(Y + t, tl.where(t == n - 1, tl.load(NEXT), old), t < n)


@triton.jit
def conv_prefill(X, W, MEM, SLOTS, OUT, n, start, STRIDE: tl.constexpr):
    # Tail-safe general path. Retain the last three unactivated inputs.
    h, tile = tl.program_id(0), tl.program_id(1)
    pos = tile * 32 + tl.arange(0, 32)[:, None]
    c = tl.arange(0, 128)[None, :]
    d = h * 128 + c
    slot = tl.load(SLOTS)
    prev = MEM + slot * STRIDE
    acc = tl.zeros((32, 128), tl.float32)
    for k in tl.static_range(4):
        t = pos - 3 + k
        x = tl.load(X + t * 4128 + d, (t >= 0) & (t < n), 0.0)
        if k < 3:
            old = tl.load(prev + (3 + t) * 2560 + d, (t < 0) & (start != 0), 0.0)
            x = tl.where(t < 0, old, x)
        acc += x.to(tl.float32) * tl.load(W + k * 2560 + d).to(tl.float32)
    tl.store(OUT + (h * n + pos) * 128 + c, acc * tl.sigmoid(acc), pos < n)
    if tile == 0:
        j = tl.arange(0, 3)[:, None]
        tail = n - 3 + j
        new = tl.load(X + tail * 4128 + d, tail >= 0, 0.0)
        prior = tl.load(prev + (3 + tail) * 2560 + d, (tail < 0) & (start != 0), 0.0)
        tl.store(prev + j * 2560 + d, tl.where(tail < 0, prior, new))


@triton.jit
def norm(X, Y, W, RES, NEXT, Q, SCALE, ADD: tl.constexpr, QUANT: tl.constexpr):
    row = tl.program_id(0)
    d = tl.arange(0, 5120)
    off = row * 5120 + d
    x = tl.load(X + off).to(tl.float32)
    if ADD:
        x += tl.load(RES + off).to(tl.float32)
        tl.store(NEXT + off, x)
    inv = tl.rsqrt(tl.sum(x * x, 0) / 5120.0 + 1.0e-6)
    w = tl.load(W + d).to(tl.float32)
    out = (x * inv * w).to(tl.bfloat16)
    if QUANT:
        v = out.to(tl.float32)
        scale = tl.max(tl.abs(v), 0) / 127.0
        quant = tl.extra.cann.libdevice.nearbyint(
            v / tl.where(scale == 0.0, 1.0, scale)
        )
        tl.store(Q + off, quant.to(tl.int8))
        tl.store(SCALE + row, scale)
    else:
        tl.store(Y + off, out)


@triton.jit
def merge_drafts(IDS, COPY, width, base):
    row = tl.program_id(0) * width
    j = tl.arange(0, 32)
    from_cache = tl.load(COPY + row) >= 0
    candidate = tl.load(COPY + row + j, j < width, 0)
    previous = tl.load(IDS + row + tl.minimum(j, base - 1))
    tl.store(IDS + row + j, tl.where(from_cache, candidate, previous), j < width)


@triton.jit
def compact_max(LOGITS, PAIR, IDS, N: tl.constexpr):
    row, part = tl.program_id(0), tl.program_id(1)
    block: tl.constexpr = N // 16
    start = part * block
    i = start + tl.arange(0, block)
    x = tl.load(LOGITS + row * N + i).to(tl.float32)
    value, j = tl.max(x, 0, return_indices=True)
    code = tl.load(IDS + start + j)
    at = row * 32 + part
    tl.store(PAIR + at, value)
    tl.store(PAIR + at + 16, code)


@triton.jit
def select_final(RESIDUAL, ATTENDED, INDEX, OUT, Q):
    row = tl.program_id(0)
    part = tl.program_id(1)
    src = tl.load(INDEX + row)
    d = part * 1280 + tl.arange(0, 1280)
    tl.store(OUT + row * 5120 + d, tl.load(RESIDUAL + src * 5120 + d))
    j = part * 384 + tl.arange(0, 384)
    tl.store(Q + row * 1536 + j, tl.load(ATTENDED + src * 1536 + j))


@triton.jit
def read_embed(ID, A, B, C, D, OUT):
    i = tl.program_id(0)
    d = tl.program_id(1) * 1280 + tl.arange(0, 1280)
    t = tl.load(ID + i)
    idx = tl.where((t >= 0) & (t < 248320), t, 0)
    address = (idx % 62080) * 5120 + d
    if idx < 62080:
        data = tl.load(A + address)
    elif idx < 124160:
        data = tl.load(B + address)
    elif idx < 186240:
        data = tl.load(C + address)
    else:
        data = tl.load(D + address)
    tl.store(OUT + i * 5120 + d, data)


@triton.jit
def join_feature(SHARDS, OUT, m):
    i = tl.program_id(0)
    rank = tl.program_id(1)
    d = tl.arange(0, 1280)
    x = tl.load(SHARDS + (rank * m + i) * 1280 + d)
    tl.store(OUT + i * 5120 + rank * 1280 + d, x)
