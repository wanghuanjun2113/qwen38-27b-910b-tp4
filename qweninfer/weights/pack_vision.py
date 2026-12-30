"""Prepare the quantized visual encoder. It executes only on the first TP rank."""

import argparse
import os
from pathlib import Path

import numpy as np

from .pack import Image, Source, bf16, fp32, nz


def pack(model, dest):
    tmp = dest.with_name(f"{dest.name}.building-{os.getpid()}")
    tmp.mkdir(parents=True)
    s = Source(model)
    out = Image(tmp, 0)

    def read(name):
        return s["model.visual." + name]

    def norm(name):
        out.put(name, read(name + ".weight"))
        out.put(name + ".b", read(name + ".bias"))

    def projection(name):
        w = read(name + ".weight")
        if w.dtype != np.int8 or np.any(read(name + ".weight_offset")):
            raise ValueError(name)
        sw = bf16(read(name + ".weight_scale").reshape(-1))
        bias = bf16(read(name + ".bias"))
        pad, more = -w.shape[0] % 32, -w.shape[1] % 32
        out.put(name, nz(np.pad(w, ((0, pad), (0, more)))))
        out.put(name + ".s", np.pad(sw, (0, pad)))
        out.put(name + ".b", np.pad(bias, (0, pad)))

    out.put("patch", nz(read("patch_embed.proj.weight").reshape(1152, 1536)))
    out.put("patch.b", read("patch_embed.proj.bias"))
    np.save(tmp / "position.npy", fp32(read("pos_embed.weight")).reshape(48, 48, 1152))
    for i in range(27):
        prefix = f"blocks.{i}."
        for n in ("norm1", "norm2"):
            norm(prefix + n)
        for a in ("attn.qkv", "attn.proj", "mlp.linear_fc1", "mlp.linear_fc2"):
            projection(prefix + a)
    norm("merger.norm")
    for i in (1, 2):
        projection(f"merger.linear_fc{i}")
    out.close()
    tmp.rename(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    pack(args.model, args.dest)
