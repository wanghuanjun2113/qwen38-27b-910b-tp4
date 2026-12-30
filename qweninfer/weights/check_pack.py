"""Offline audit of the live TP4 images. Read packed data back in logical order."""

import json
import sys
import time
from pathlib import Path

import numpy as np

from .pack import Source, bf16, fp32


def check(model, root):
    src = Source(model)
    spec = json.loads((root / "manifest.json").read_bytes())
    nbytes = count = 0
    start = time.monotonic()

    for rank in range(4):
        file = root / f"{rank}.bin"
        if file.stat().st_size != spec["sizes"][rank]:
            raise ValueError("bad rank size")
        index = {}
        end = 0
        for line in (root / f"{rank}.idx").read_text().splitlines():
            key, off, n = line.split()
            off, n = int(off), int(n)
            if key in index or off < end or off % 512 or n <= 0:
                raise ValueError("overlapping or misaligned image")
            index[key] = off, n
            end = off + n

        def unpack(key, shape, dtype, tiled=False):
            off, length = index.pop(key)
            if length != int(np.prod(shape)) * np.dtype(dtype).itemsize:
                raise ValueError(f"{rank}/{key} wrong shape {shape}")
            data = np.memmap(file, mode="r", offset=off, dtype=dtype, shape=shape)
            if tiled:
                rows, cols = shape
                c = 32 // data.itemsize
                data = data.reshape(cols // c, rows, c).transpose(1, 0, 2).reshape(shape)
            return data

        def verify(loaded, expected, name):
            nonlocal count, nbytes
            if not np.array_equal(loaded, expected):
                raise ValueError(f"{rank}/{name} mismatched logical contents")
            nbytes += loaded.nbytes
            count += 1

        def matrix(key, paths, row=False, paired=False, replicate=False):
            weights, scales = [], []
            for path in paths:
                v = src[path + ".weight"]
                s = src[path + ".weight_scale"].reshape(-1)
                if row:
                    width = v.shape[1] // 4
                    weights.append(v[:, rank * width : (rank + 1) * width])
                    scales.append(s)
                elif replicate:
                    weights.append(v)
                    scales.append(s)
                else:
                    ranges = [(0, len(v))]
                    if path.endswith("in_proj_qkv"):
                        ranges = [(0, 2048), (2048, 4096), (4096, len(v))]
                    for start, end in ranges:
                        d = (end - start) // 4
                        sl = slice(start + rank * d, start + (rank + 1) * d)
                        weights.append(v[sl])
                        scales.append(s[sl])
            k = weights[0].shape[1]
            raw = sum(len(w) for w in weights)
            n = ((raw + 31) // 32) * 32
            w = unpack(key, (k, n) if row else (n, k), np.int8, True)
            if row:
                w = w.T
            s = unpack(key + ".s", (n,), np.uint16)
            verify(unpack(key + ".f", (n,), np.float32), fp32(s), key + ".f")
            if paired:
                w = w.reshape(-1, 2, 128, k).transpose(1, 0, 2, 3).reshape(n, k)
                s = s.reshape(-1, 2, 128).transpose(1, 0, 2).reshape(n)
            if np.any(w[raw:]) or np.any(s[raw:]):
                raise ValueError("nonzero padding")
            i = 0
            for a, b in zip(weights, scales, strict=True):
                verify(w[i : i + len(a)], a, key)
                verify(s[i : i + len(b)], bf16(b), key + ".s")
                i += len(a)

        base = "model.language_model."
        for key, path in (("embed", base + "embed_tokens.weight"), ("head", "lm_head.weight")):
            original = src[path][rank * 62080 : (rank + 1) * 62080]
            # Large vocabulary matrices are audited in tiles without mapping the entire file.
            off, n = index.pop(key)
            if n != original.nbytes:
                raise ValueError("vocabulary size mismatch")
            if key == "head":
                values = np.memmap(file, mode="r", offset=off, dtype=np.uint16, shape=(320, 62080, 16))
                for j in range(320):
                    verify(values[j], original[:, j * 16 : j * 16 + 16], key)
            else:
                verify(
                    np.memmap(file, mode="r", offset=off, dtype=np.uint16, shape=original.shape),
                    original,
                    key,
                )
            del original
        for i in range(65):
            k = f"l{i}."
            p = base + f"layers.{i}." if i != 64 else "mtp.layers.0."
            for short, full in (("in", "input_layernorm"), ("mid", "post_attention_layernorm")):
                verify(
                    unpack(k + short, (5120,), np.uint16),
                    bf16(1 + fp32(src[p + full + ".weight"])),
                    k + short,
                )
            if i % 4 == 3 or i == 64:
                a = p + "self_attn."
                matrix(k + "proj", [a + x + "_proj" for x in "qkv"])
                matrix(k + "out", [a + "o_proj"], row=True)
                for j in "qk":
                    verify(
                        unpack(k + j, (256,), np.uint16), bf16(1 + fp32(src[a + j + "_norm.weight"])), k + j
                    )
            else:
                a = p + "linear_attn."
                matrix(k + "proj", [a + "in_proj_" + t for t in ("qkv", "z", "b", "a")])
                matrix(k + "out", [a + "out_proj"], row=True)
                for key, path in (("log", "A_log"), ("bias", "dt_bias")):
                    verify(
                        unpack(k + key, (12,), np.float32),
                        fp32(src[a + path][rank * 12 : (rank + 1) * 12]),
                        k + key,
                    )
                verify(unpack(k + "g", (128,), np.uint16), src[a + "norm.weight"], k + "g")
                conv = src[a + "conv1d.weight"][:, 0]
                v = np.concatenate(
                    [
                        conv[b + d * rank : b + d * (rank + 1)]
                        for b, d in ((0, 512), (2048, 512), (4096, 1536))
                    ]
                )
                verify(unpack(k + "conv", (4, 2560), np.uint16), v.T, k + "conv")
            matrix(k + "ff", [p + "mlp.gate_proj", p + "mlp.up_proj"], paired=i < 64)
            matrix(k + "down", [p + "mlp.down_proj"], row=True)
        matrix("mtp.fc", ["mtp.fc"], replicate=True)
        for key, path in (
            ("norm", base + "norm"),
            ("mtp.embed", "mtp.pre_fc_norm_embedding"),
            ("mtp.hidden", "mtp.pre_fc_norm_hidden"),
            ("mtp.norm", "mtp.norm"),
        ):
            verify(unpack(key, (5120,), np.uint16), bf16(1 + fp32(src[path + ".weight"])), key)
        if sorted(index.keys()) != ["mtp.head", "mtp.head.s", "rope"]:
            raise ValueError("unexpected unchecked tensors")
        print(
            json.dumps(
                dict(
                    rank=rank,
                    checks=count,
                    checked_bytes=nbytes,
                    derived_not_compared=sorted(index),
                    elapsed=time.monotonic() - start,
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    check(*map(Path, sys.argv[1:]))
