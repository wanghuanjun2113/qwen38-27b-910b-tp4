"""Two TP4 exchanges. Rows are assigned round-robin, without padding any logical token."""

import triton
import triton.language as tl


@triton.jit
def distribute(X, SW, SX, R0, R1, R2, R3, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + row * 5120 + col).to(tl.float32)
    gain = tl.load(SW + col).to(tl.float32) * tl.load(SX + row)
    y = (x * gain).to(tl.bfloat16)
    pos = row // 4 * 5120 + col
    dst = row % 4
    if dst == 0:
        tl.store(R0 + pos, y)
    elif dst == 1:
        tl.store(R1 + pos, y)
    elif dst == 2:
        tl.store(R2 + pos, y)
    else:
        tl.store(R3 + pos, y)


@triton.jit
def add16(a, b):
    return (a + b).to(tl.bfloat16).to(tl.float32)


@triton.jit
def combine(
    A,
    B,
    C,
    D,
    RES,
    GAMMA,
    NEXT,
    Q0,
    Q1,
    Q2,
    Q3,
    S0,
    S1,
    S2,
    S3,
    rank,
    count,
    KIND: tl.constexpr,
    MODE: tl.constexpr,
    FINAL: tl.constexpr,
):
    local = tl.program_id(0)
    t = 4 * local + rank
    if t < count:
        cols = tl.arange(0, 5120)
        read = local * 5120 + cols
        write = t * 5120 + cols
        a = tl.load(A + read).to(tl.float32)
        b = tl.load(B + read).to(tl.float32)
        c = tl.load(C + read).to(tl.float32)
        d = tl.load(D + read).to(tl.float32)
        if KIND == 0:
            total = (a + b) + (c + d)
        elif KIND == 1:
            total = add16(a, b) + add16(c, d)
        elif KIND == 2:
            total = add16(a, c) + add16(b, d)
        elif KIND == 3:
            total = add16(a, d) + add16(b, c)
        else:
            total = add16(add16(a, b), c) + d
        x = total.to(tl.bfloat16).to(tl.float32) + tl.load(RES + write).to(tl.float32)
        tl.store(NEXT + write, x)
        if MODE == 2:
            x = x.to(tl.bfloat16).to(tl.float32)
        if MODE == 0:
            inv = tl.rsqrt(tl.sum(x * x, 0) / 5120.0 + 1.0e-6)
        else:
            inv = 1.0 / tl.sqrt(tl.sum(x * x, 0) / 5120.0 + 1.0e-6)
        normalized = x * inv
        if MODE >= 2:
            normalized = normalized.to(tl.bfloat16).to(tl.float32)
        out = normalized * tl.load(GAMMA + cols).to(tl.float32)
        if MODE != 1:
            out = out.to(tl.bfloat16).to(tl.float32)
        if FINAL:
            q = out.to(tl.bfloat16)
        else:
            scale = tl.max(tl.abs(out), 0) / 127.0
            q = tl.extra.cann.libdevice.nearbyint(
                out / tl.where(scale == 0.0, 1.0, scale)
            ).to(tl.int8)
            tl.store(S0 + t, scale)
            tl.store(S1 + t, scale)
            tl.store(S2 + t, scale)
            tl.store(S3 + t, scale)
        tl.store(Q0 + write, q)
        tl.store(Q1 + write, q)
        tl.store(Q2 + write, q)
        tl.store(Q3 + write, q)


@triton.jit
def local_sum(A, B, C, D, OUT):
    x = tl.program_id(0) * 5120 + tl.program_id(1) * 1280 + tl.arange(0, 1280)
    a = tl.load(A + x).to(tl.float32)
    b = tl.load(B + x).to(tl.float32)
    c = tl.load(C + x).to(tl.float32)
    d = tl.load(D + x).to(tl.float32)
    tl.store(OUT + x, add16(a, c) + add16(b, d))
