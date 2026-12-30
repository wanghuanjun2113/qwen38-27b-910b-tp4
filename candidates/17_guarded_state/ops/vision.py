"""Small layout and elementwise kernels for a spatially merged ViT."""

import triton
import triton.language as tl
from triton.language.extra.cann.extension import extract_slice, insert_slice


@triton.jit
def normalize(X, W, B, Y):
    row = tl.program_id(0)
    j = tl.arange(0, 1152)
    x = tl.load(X + row * 1152 + j).to(tl.float32)
    weight = tl.load(W + j).to(tl.float32)
    bias = tl.load(B + j).to(tl.float32)
    x -= tl.sum(x, 0) / 1152.0
    inv = tl.rsqrt(tl.sum(x * x, 0) / 1152.0 + 1.0e-6)
    tl.store(Y + row * 1152 + j, x * inv * weight + bias)


@triton.jit
def vadd(X, Y, B, Z, PATCH: tl.constexpr):
    j = tl.arange(0, 1152)
    d = tl.program_id(0) * 1152 + j
    value = tl.load(X + d).to(tl.float32)
    if PATCH:
        value = (value + tl.load(B + j).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    tl.store(Z + d, value + tl.load(Y + d).to(tl.float32))


@triton.jit
def vrotate(X, ROT, Q, K, V):
    row = tl.program_id(0)
    j = tl.arange(0, 1152)
    d = tl.arange(0, 36)
    cos = tl.load(ROT + row * 72 + d)[None, :]
    sin = tl.load(ROT + row * 72 + 36 + d)[None, :]
    for a in tl.static_range(2):
        heads = tl.load(X + row * 3456 + a * 1152 + j).reshape(16, 72).to(tl.float32)
        x = extract_slice(heads, (0, 0), (16, 36), (1, 1))
        y = extract_slice(heads, (0, 36), (16, 36), (1, 1))
        joined = insert_slice(heads, x * cos - y * sin, (0, 0), (16, 36), (1, 1))
        joined = insert_slice(joined, x * sin + y * cos, (0, 36), (16, 36), (1, 1))
        if a == 0:
            tl.store(Q + row * 1152 + j, joined.reshape(1152))
        else:
            tl.store(K + row * 1152 + j, joined.reshape(1152))
    tl.store(V + row * 1152 + j, tl.load(X + row * 3456 + 2304 + j))


@triton.jit
def mrope(THW, TABLE, OUT):
    t = tl.program_id(0)
    j = tl.arange(0, 64)
    channel = j % 32
    ti = tl.load(THW + t * 3)
    h = tl.load(THW + t * 3 + 1)
    w = tl.load(THW + t * 3 + 2)
    pos = tl.where(
        channel % 3 == 1, h, tl.where((channel % 3 == 2) & (channel < 30), w, ti)
    )
    tl.store(OUT + t * 64 + j, tl.load(TABLE + pos * 64 + j))
