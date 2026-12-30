"""TP4 vector math adapted from the workspace NetInfer c4d2385 kernels.py.
Only device math is shared. These functions are compiled offline for the native runner.
"""

import triton
import triton.language as tl
from triton.language.extra.cann.extension import extract_slice, insert_slice


@triton.jit
def _rotate(x, gamma, angles, R: tl.constexpr):
    inv = (1.0 / tl.sqrt(tl.sum(x * x, axis=1) / 256.0 + 1.0e-6))[:, None]
    y = x * inv * gamma.to(tl.float32)
    u = extract_slice(y, (0, 0), (R, 32), (1, 1))
    v = extract_slice(y, (0, 32), (R, 32), (1, 1))
    cos = tl.load(angles + tl.arange(0, 32)[None, :]).to(tl.float32)
    sin = tl.load(angles + 32 + tl.arange(0, 32)[None, :]).to(tl.float32)
    y = insert_slice(y, u * cos - v * sin, (0, 0), (R, 32), (1, 1))
    return insert_slice(y, u * sin + v * cos, (0, 32), (R, 32), (1, 1))


@triton.jit
def _store_pair(K, V, pos, key, value):
    base = (pos // 128) * 32768 + (pos % 128) * 16
    addr = base + tl.arange(0, 16)[:, None] * 2048 + tl.arange(0, 16)[None, :]
    tl.store(K + addr, key.reshape(16, 16))
    tl.store(V + addr, value.reshape(16, 16))


@triton.jit
def _qkv(X, QW, KW, ROT, Q, K, V, G, SW, SA, LOC, SCALE_QUERY: tl.constexpr):
    t = tl.program_id(0)
    pairs = tl.load(X + t * 3584 + tl.arange(0, 3584)).reshape(7, 512)
    if SW is not None:
        scale = tl.load(SW + tl.arange(0, 3584)).reshape(7, 512).to(tl.float32)
        pairs = (pairs.to(tl.float32) * (scale * tl.load(SA + t))).to(tl.bfloat16)
    x = extract_slice(pairs, (0, 0), (7, 256), (1, 1)).to(tl.float32)
    other = extract_slice(pairs, (0, 256), (7, 256), (1, 1))
    d = tl.arange(0, 256)
    gamma = tl.broadcast_to(tl.load(QW + d)[None, :], (7, 256))
    gamma = insert_slice(gamma, tl.load(KW + d)[None, :], (6, 0), (1, 256), (1, 1))
    y = _rotate(x, gamma, ROT + t * 64, 7)
    q = t * 1536 + tl.arange(0, 1536)
    key = extract_slice(y, (6, 0), (1, 256), (1, 1))
    value = extract_slice(other, (6, 0), (1, 256), (1, 1))
    query = extract_slice(y, (0, 0), (6, 256), (1, 1)).reshape(1536)
    tl.store(Q + q, query * 0.0625 if SCALE_QUERY else query)
    tl.store(G + q, extract_slice(other, (0, 0), (6, 256), (1, 1)).reshape(1536))
    if LOC is not None:
        # Store the 16 feature groups directly into one physical 128-token page.
        pos = tl.load(LOC + t).to(tl.int32)
        _store_pair(K, V, pos, key, value)


@triton.jit
def _apply_gate(X, G, OUT):
    j = tl.program_id(0) * 1536 + tl.arange(0, 1536)
    x = tl.load(X + j).to(tl.float32)
    gate = tl.sigmoid(tl.load(G + j).to(tl.float32)).to(tl.bfloat16)
    tl.store(OUT + j, x * gate.to(tl.float32))


@triton.jit
def _softplus(z):
    x = tl.exp(-tl.abs(z))
    u = x + 1.0
    return tl.maximum(z, 0.0) + (tl.log(u) + (x - (u - 1.0)) / u)


@triton.jit(do_not_specialize=["n"])
def _gates(X, A, DT, G, B, n, EXACT: tl.constexpr):
    t = tl.program_id(0) * 64 + tl.arange(0, 64)[:, None]
    h = tl.arange(0, 16)[None, :]
    p = t * 4128 + 4096 + h
    valid = (h < 12) & (t < n)
    a = tl.load(X + p + 12, valid, 0.0).to(tl.float32)
    b = tl.load(X + p, valid, 0.0).to(tl.float32)
    s = a + tl.load(DT + h, h < 12, 0.0)
    softplus = _softplus(s) if EXACT else tl.where(s > 20.0, s, tl.log(1.0 + tl.exp(s)))
    decay = -tl.exp(tl.load(A + h, h < 12, 0.0)) * softplus
    beta = tl.sigmoid(b)
    tl.store(G + t * 12 + h, decay, valid)
    tl.store(B + t * 12 + h, beta, valid)


@triton.jit(do_not_specialize=["rows"])
def _norm_gate(X, PROJ, W, OUT, rows, SW, SA, BLOCK: tl.constexpr):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)[:, None]
    d = tl.arange(0, 128)[None, :]
    x = tl.load(X + row * 128 + d, row < rows, 0.0).to(tl.float32)
    z = tl.load(
        PROJ + row // 12 * 4128 + 2560 + row % 12 * 128 + d, row < rows, 0.0
    ).to(tl.float32)
    if SW is not None:
        gain = tl.load(SW + 2560 + row % 12 * 128 + d).to(tl.float32) * tl.load(
            SA + row // 12, row < rows, 0.0
        )
        z = (z * gain).to(tl.bfloat16).to(tl.float32)
    w = tl.load(W + d).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, axis=1) / 128.0 + 1.0e-6)
    tl.store(
        OUT + row * 128 + d, x * inv[:, None] * w * (z * tl.sigmoid(z)), row < rows
    )


@triton.jit
def _swiglu(X, Y, S, W, A, PAIRED: tl.constexpr):
    row = tl.program_id(0)
    # Load once in physical order. Gate and up alternate in tiles of 128 in the
    # target layers; MTP stores the two complete projections consecutively.
    size: tl.constexpr = 128 if PAIRED else 4352
    blocks: tl.constexpr = 4352 // size
    d = tl.arange(0, 8704)
    x = tl.load(X + row * 8704 + d).to(tl.float32)
    sw = tl.load(W + d).to(tl.float32)
    values = (x * (sw * tl.load(A + row))).to(tl.bfloat16).reshape(blocks, 2 * size)
    gate = (
        extract_slice(values, (0, 0), (blocks, size), (1, 1))
        .reshape(4352)
        .to(tl.float32)
    )
    up = (
        extract_slice(values, (0, size), (blocks, size), (1, 1))
        .reshape(4352)
        .to(tl.float32)
    )
    col = tl.arange(0, 4352)
    value = (gate * tl.sigmoid(gate) * up).to(tl.bfloat16).to(tl.float32)
    amax = tl.max(tl.abs(value), axis=0)
    scale = amax / 127.0
    q = tl.extra.cann.libdevice.nearbyint(value / tl.where(amax == 0.0, 1.0, scale))
    tl.store(Y + row * 4352 + col, q.to(tl.int8))
    tl.store(S + row, scale)


@triton.jit
def _conv_gates(
    X,
    CONV,
    WEIGHTS,
    LOG_A,
    DT,
    SLOTS,
    STAGED,
    QKV,
    GATES,
    SW,
    SA,
    W: tl.constexpr,
    EXACT: tl.constexpr,
):
    h = tl.program_id(0)
    row = tl.program_id(1)
    PAD: tl.constexpr = 2 if W == 1 else W
    t = tl.arange(0, PAD)
    read = tl.minimum(t, W - 1) if W == 1 else t
    if h == 20:
        j = tl.arange(0, 16)
        base = X + row * W * 4128 + 4096 + read[:, None] * 4128 + j[None, :]
        keep = (t[:, None] < PAD) & (j[None, :] < 12)
        bias = tl.load(DT + j, j < 12, 0.0)
        z = tl.load(base + 12, keep, 0.0)
        b = tl.load(base, keep, 0.0)
        if SW is not None:
            scale = tl.load(SA + row * W + read)[:, None]
            wb = tl.load(SW + 4096 + j).to(tl.float32)
            wa = tl.load(SW + 4108 + j).to(tl.float32)
            z = (z.to(tl.float32) * (scale * wa[None, :])).to(tl.bfloat16)
            b = (b.to(tl.float32) * (scale * wb[None, :])).to(tl.bfloat16)
        z = z.to(tl.float32) + bias[None, :]
        a = -tl.exp(tl.load(LOG_A + j, j < 12, 0.0))
        beta = tl.sigmoid(b.to(tl.float32))
        softplus = (
            _softplus(z) if EXACT else tl.where(z > 20.0, z, tl.log(1.0 + tl.exp(z)))
        )
        decay = tl.exp(a[None, :] * softplus)
        off = (row * 2 * W + t[:, None]) * 16 + j[None, :]
        if W == 1:
            tl.store(GATES + off, decay, t[:, None] < W)
            tl.store(GATES + off + W * 16, beta, t[:, None] < W)
        else:
            tl.store(GATES + off, decay)
            tl.store(GATES + off + W * 16, beta)
    else:
        d = tl.arange(0, 128)
        slot = tl.load(SLOTS + row)
        line = CONV + slot * 3 * 2560 + h * 128
        old = tl.load(line + tl.arange(0, 3)[:, None] * 2560 + d[None, :])
        new = tl.load(X + (row * W + read[:, None]) * 4128 + h * 128 + d[None, :])
        if SW is not None:
            scale = tl.load(SA + row * W + read)[:, None]
            ww = tl.load(SW + h * 128 + d).to(tl.float32)
            new = (new.to(tl.float32) * (ww[None, :] * scale)).to(tl.bfloat16)
        buf = tl.zeros((PAD + 3, 128), dtype=tl.bfloat16)
        buf = insert_slice(buf, old, (0, 0), (3, 128), (1, 1))
        buf = insert_slice(buf, new, (3, 0), (PAD, 128), (1, 1))
        out = tl.zeros((PAD, 128), dtype=tl.float32)
        for k in tl.static_range(4):
            x = extract_slice(buf, (k, 0), (PAD, 128), (1, 1)).to(tl.float32)
            weight = tl.load(WEIGHTS + k * 2560 + h * 128 + d).to(tl.float32)
            out += x * weight[None, :]
        hist = extract_slice(buf, (1, 0), (W + 2, 128), (1, 1))
        # After verification the accepted three-row window replaces the live history.
        staged = STAGED + row * (W + 2) * 2560 + h * 128
        tl.store(staged + tl.arange(0, W + 2)[:, None] * 2560 + d[None, :], hist)
        out = (out * tl.sigmoid(out)).to(tl.bfloat16).to(tl.float32)
        if h < 8:
            ratio = tl.where(h < 4, 0.08838834764831845, 1.0)
            if EXACT:
                out = (
                    out
                    * (1.0 / tl.sqrt(tl.sum(out * out, 1) + 1.0e-6))[:, None]
                    * ratio
                )
            else:
                out *= (ratio * tl.rsqrt(tl.sum(out * out, 1) + 1.0e-6))[:, None]
        h = tl.where(h < 4, h * 2 + 1, tl.where(h < 8, (h - 4) * 2, h))
        if W == 1:
            tl.store(
                QKV + ((row * 20 + h) * W + t[:, None]) * 128 + d[None, :],
                out,
                t[:, None] < W,
            )
        else:
            tl.store(QKV + ((row * 20 + h) * W + t[:, None]) * 128 + d[None, :], out)


@triton.jit(do_not_specialize=["n"])
def _conv(
    X,
    WEIGHT,
    HISTORY,
    OUT,
    n,
    SLOT,
    STRIDE: tl.constexpr,
    COLD: tl.constexpr,
    T: tl.constexpr,
):
    tile, h = tl.program_id(0), tl.program_id(1)
    t = tile * T + tl.arange(0, T)[:, None]
    d = h * 128 + tl.arange(0, 128)[None, :]
    x = tl.load(X + t * 4128 + d, t < n, 0.0)
    p = tl.arange(0, 3)[:, None]
    if tile == 0:
        base = HISTORY + tl.load(SLOT) * STRIDE
        if COLD:
            old = tl.zeros((3, 128), tl.bfloat16)
        else:
            old = tl.load(base + p * 2560 + d)
        last = n - 3 + p
        newest = tl.load(X + last * 4128 + d)
        tl.store(base + p * 2560 + d, newest)
    else:
        old = tl.load(X + (tile * T - 3 + p) * 4128 + d)
    buf = tl.zeros((T + 3, 128), tl.bfloat16)
    buf = insert_slice(buf, old, (0, 0), (3, 128), (1, 1))
    buf = insert_slice(buf, x, (3, 0), (T, 128), (1, 1))
    y = tl.zeros((T, 128), tl.float32)
    for k in tl.static_range(4):
        window = extract_slice(buf, (k, 0), (T, 128), (1, 1))
        y += window.to(tl.float32) * tl.load(WEIGHT + k * 2560 + d).to(tl.float32)
    off = (h * n + t) * 128 + tl.arange(0, 128)[None, :]
    tl.store(OUT + off, y * tl.sigmoid(y), t < n)


@triton.jit
def _rescale(ACC, WEIGHT, ACT, OUT, B: tl.constexpr):
    row = tl.program_id(0)
    j = tl.program_id(1) * B + tl.arange(0, B)
    x = tl.load(ACC + row * 5120 + j).to(tl.float32)
    w = tl.load(WEIGHT + j).to(tl.float32)
    tl.store(OUT + row * 5120 + j, x * (w * tl.load(ACT + row)))


@triton.jit
def _state_copy(A, B, ROWS, SCATTER: tl.constexpr, BLOCK: tl.constexpr):
    vi, kj, h = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    slot = tl.load(ROWS + h // 12)
    selected = slot * 12 + h % 12
    src, dst = (h, selected) if SCATTER else (selected, h)
    i = vi * BLOCK + tl.arange(0, BLOCK)
    j = kj * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(A + src * 16384 + i[:, None] * 128 + j[None, :])
    tl.store(B + dst * 16384 + j[:, None] * 128 + i[None, :], tl.trans(x))


@triton.jit
def _channel_gate(X, W, LOG_A, G, B, n):
    tok = tl.program_id(0) * 64 + tl.arange(0, 64)[:, None]
    h = tl.arange(0, 16)[None, :]
    valid = (tok < n) & (h < 12)
    raw = X + tok * 4128 + 4096 + h
    a = tl.load(raw + 12, valid, 0.0).to(tl.float32)
    b = tl.load(raw, valid, 0.0).to(tl.float32)
    z = a + tl.load(W + h, h < 12, 0.0)
    softplus = tl.where(z > 20.0, z, tl.log(1.0 + tl.exp(z)))
    g = -tl.exp(tl.load(LOG_A + h, h < 12, 0.0)) * softplus
    index = h * n + tok
    tl.store(G + index, g, valid)
    tl.store(B + index, tl.sigmoid(b), valid)


@triton.jit(do_not_specialize=["n"])
def _pack_heads(X, Z, W, Y, n):
    # One vector tile reads four contiguous token positions per recurrent head.
    t = tl.program_id(0) * 4 + tl.arange(0, 4)
    h = tl.arange(0, 12)
    d = tl.arange(0, 128)
    index = (h[:, None, None] * n + t[None, :, None]) * 128 + d[None, None, :]
    x = (
        tl.load(X + index, t[None, :, None] < n, 0.0)
        .permute(1, 0, 2)
        .reshape(48, 128)
        .to(tl.float32)
    )
    ch = tl.arange(0, 1536)[None, :]
    z = tl.load(Z + t[:, None] * 4128 + 2560 + ch, t[:, None] < n, 0.0).to(tl.float32)
    w = tl.load(W + d).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, 1) / 128.0 + 1.0e-6)
    y = (x * inv[:, None] * w[None, :]).reshape(4, 1536)
    tl.store(
        Y + t[:, None] * 1536 + ch,
        (y * (z * tl.sigmoid(z))).to(tl.bfloat16),
        t[:, None] < n,
    )
