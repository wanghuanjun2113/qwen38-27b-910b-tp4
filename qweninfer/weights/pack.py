"""Offline: ModelSlim tensors -> four flat, page-aligned device images."""

import argparse
import hashlib
import json
import mmap
import os
import struct
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

# Different releases share model_type=qwen3_5. Restrict this packer to the tested layout.
FILES = {
    "config.json": "191e0af232104ed8b65258cf3fb2b842e288008baca7633c11b82a1ac7203aab",
    "quant_model_description.json": "ae7835acbab2264a4e9940e1b45507fdc80be75b527fec2dbc21f0701c7c178b",
    "quant_model_weights.safetensors.index.json": "939c73d639e0ad8b758e7d9f17b282b0d2ce5fbc39ce751fbd2b49ef508cbe92",
    "tokenizer.json": "0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3",
    "chat_template.jinja": "c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041",
}


def bf16(x):
    u = np.asarray(x, np.float32).view(np.uint32)
    return ((u + 32767 + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def fp32(x):
    return (x.astype(np.uint32) << 16).view(np.float32)


def nz(matrix):
    """[N,K] -> [K/C0,N/16,16,C0] tiled storage for the right-hand operand."""
    n, k = matrix.shape
    c0 = 32 // matrix.itemsize
    return matrix.reshape(n // 16, 16, k // c0, c0).transpose(2, 0, 1, 3).copy()


def shard(x, rank, row=False, qkv=False):
    if qkv:
        # Grouped delta attention uses 16 Q heads, 16 K heads and 48 V heads.
        return np.concatenate([shard(y, rank) for y in np.split(x, [2048, 4096])])
    return np.split(x, 4, axis=int(row))[rank]


class Source:
    def __init__(self, path):
        self.items = {}
        for file in sorted(path.glob("quant_model_weights-*.safetensors")):
            with file.open("rb") as f:
                (size,) = struct.unpack("<Q", f.read(8))
                header = json.loads(f.read(size))
            for name, v in header.items():
                if name == "__metadata__":
                    continue
                start, end = v["data_offsets"]
                if name in self.items or size + 8 + end > file.stat().st_size:
                    raise ValueError(f"corrupt tensor {name}")
                self.items[name] = file, size + 8 + start, v["dtype"], tuple(v["shape"])
        if (
            self.items.keys()
            != json.loads((path / "quant_model_weights.safetensors.index.json").read_bytes())[
                "weight_map"
            ].keys()
        ):
            raise ValueError("checkpoint index and tensor files disagree")

    def __getitem__(self, name):
        file, offset, typ, shape = self.items[name]
        dtype = {"I8": np.int8, "F32": np.float32, "BF16": np.uint16}[typ]
        return np.memmap(file, dtype=dtype, mode="r", offset=offset, shape=shape)


class Image:
    """Write aligned windows directly, without retaining dirty weight images in the page cache."""

    def __init__(self, path, rank):
        self.fd = os.open(path / f"{rank}.bin", os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_DIRECT, 0o644)
        self.index = (path / f"{rank}.idx").open("w")
        self.window = mmap.mmap(-1, 8 << 20)
        self.total = 0

    def flush(self):
        size = self.window.tell()
        if size and os.write(self.fd, memoryview(self.window)[:size]) != size:
            raise OSError("incomplete direct write")
        self.window.seek(0)

    def write(self, data):
        view = memoryview(data).cast("B")
        offset = 0
        while offset < len(view):
            n = min(len(view) - offset, len(self.window) - self.window.tell())
            self.window.write(view[offset : offset + n])
            self.total += n
            offset += n
            if self.window.tell() == len(self.window):
                self.flush()

    def put(self, name, x):
        self.write(bytes(-self.total % 512))
        print(name, self.total, x.nbytes, file=self.index)
        self.write(np.ascontiguousarray(x))

    def close(self):
        self.write(bytes(-self.total % 4096))
        self.flush()
        self.window.close()
        os.close(self.fd)
        self.index.close()


def pack(source, out, rank):
    dst = Image(out, rank)
    put = dst.put

    def norm(name, key):
        put(name, bf16(fp32(source[key + ".weight"]) + 1.0))

    def linear(name, *keys, row=False, repeat=False, paired=False):
        mats, scales = [], []
        for k in keys:
            w, s = source[k + ".weight"], source[k + ".weight_scale"].reshape(-1)
            if w.dtype != np.int8 or np.any(source[k + ".weight_offset"]):
                raise ValueError(f"expected signed symmetric W8 at {k}")
            qkv = k.endswith(".in_proj_qkv")
            mats.append(w if repeat else shard(w, rank, row=row, qkv=qkv))
            scales.append(s if row or repeat else shard(s, rank, qkv=qkv))
        w = np.concatenate(mats)
        s = np.concatenate(scales)
        if paired:
            w = w.reshape(2, -1, 128, w.shape[1]).transpose(1, 0, 2, 3).reshape(w.shape)
            s = s.reshape(2, -1, 128).transpose(1, 0, 2).reshape(-1)
        if pad := -len(s) % 32:
            w = np.pad(w, ((0, pad), (0, 0)))
            s = np.pad(s, (0, pad))
        put(name, nz(w.T if row else w))
        put(name + ".s", bf16(s))
        put(name + ".f", fp32(bf16(s)))

    base = "model.language_model."
    put("embed", shard(source[base + "embed_tokens.weight"], rank))
    for i in range(65):
        p = f"l{i}."
        b = f"{base}layers.{i}." if i < 64 else "mtp.layers.0."
        norm(p + "in", b + "input_layernorm")
        norm(p + "mid", b + "post_attention_layernorm")
        if i % 4 == 3 or i == 64:
            a = b + "self_attn."
            linear(p + "proj", *(a + t + "_proj" for t in "qkv"))
            norm(p + "q", a + "q_norm")
            norm(p + "k", a + "k_norm")
            linear(p + "out", a + "o_proj", row=True)
        else:
            a = b + "linear_attn."
            linear(p + "proj", *(a + "in_proj_" + t for t in ("qkv", "z", "b", "a")))
            linear(p + "out", a + "out_proj", row=True)
            put(p + "conv", shard(source[a + "conv1d.weight"], rank, qkv=True)[:, 0].T)
            put(p + "log", fp32(shard(source[a + "A_log"], rank)))
            put(p + "bias", fp32(shard(source[a + "dt_bias"], rank)))
            put(p + "g", source[a + "norm.weight"])
        linear(p + "ff", b + "mlp.gate_proj", b + "mlp.up_proj", paired=i < 64)
        linear(p + "down", b + "mlp.down_proj", row=True)
    norm("norm", base + "norm")
    norm("mtp.embed", "mtp.pre_fc_norm_embedding")
    norm("mtp.hidden", "mtp.pre_fc_norm_hidden")
    norm("mtp.norm", "mtp.norm")
    linear("mtp.fc", "mtp.fc", repeat=True)
    # The draft uses a quantized head. The target always verifies with original BF16 weights.
    head = shard(source["lm_head.weight"], rank)
    put("head", nz(head))
    q, scales = np.empty(head.shape, np.int8), []
    for offset in range(0, len(head), 512):
        x = fp32(head[offset : offset + 512])
        scale = np.max(np.abs(x), axis=1) / 127
        scales.append(scale)
        q[offset : offset + len(x)] = np.rint(x / np.where(scale == 0, 1.0, scale)[:, None])
    put("mtp.head", nz(q.T))
    put("mtp.head.s", bf16(np.concatenate(scales)))
    put("rope", np.load(out / "rope.npy", mmap_mode="r"))
    dst.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    begin = time.monotonic()
    for name, sha in FILES.items():
        if hashlib.sha256((args.model / name).read_bytes()).hexdigest() != sha:
            raise ValueError(f"unexpected {name} for Qwen3.8-27B-W8A8")
    tmp = args.output.with_name(args.output.name + f".building-{os.getpid()}")
    tmp.mkdir(parents=True)
    # Match the FP32 sin/cos implementation used to generate the BF16 reference.
    # PyTorch is a build-time dependency only.
    os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    import torch

    torch.set_num_threads(1)
    freq = 1 / (10_000_000 ** (torch.arange(0, 64, 2, dtype=torch.float32) / 64))
    phase = torch.outer(torch.arange(262272, dtype=torch.float32), freq)
    table = torch.cat((phase.cos(), phase.sin()), dim=1).bfloat16()
    np.save(tmp / "rope.npy", table.view(torch.uint16).numpy())
    del table, phase
    source = Source(args.model)
    with ProcessPoolExecutor(4) as pool:
        jobs = {pool.submit(pack, source, tmp, rank): rank for rank in range(4)}
        for job in as_completed(jobs):
            job.result()
            print(f"rank={jobs[job]} total_seconds={time.monotonic() - begin:.3f}", flush=True)
    (tmp / "rope.npy").unlink()
    meta = {
        "layout": 1,
        "tp": 4,
        "model": FILES,
        "seconds": time.monotonic() - begin,
        "sizes": [(tmp / f"{i}.bin").stat().st_size for i in range(4)],
    }
    (tmp / "manifest.json").write_text(json.dumps(meta, indent=2))
    tmp.rename(args.output)


if __name__ == "__main__":
    main()
