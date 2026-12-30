"""Compile AIV kernels without opening an NPU. One output file per specialization."""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
import blocks
import partition
import routes
import triton
import vision
from triton.backends.ascend.driver import NPUUtils
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

# The packaged 3.6 backend still queries NPUUtils in the final lowering pass.
# The compilation target is fixed. The runtime checks the physical device again.
NPUUtils.get_arch = lambda self: "Ascend910B4"
NPUUtils.get_device_core = lambda self: (20, 40)

TYPES = {"b": "*bf16", "f": "*fp32", "i": "*i32", "l": "*i64", "q": "*i8", "n": "i32"}


def variants():
    yield "sample_keys", routes.sample_keys, "bin", ()
    yield "local_sum", partition.local_sum, "bbbbb", ()
    for block in (512, 1280, 2560, 5120):
        yield f"dist{block}", partition.distribute, "ibfbbbb", (block,)
    for mode in (1, 2, 3):
        yield f"owner{mode}", partition.combine, "bbbbbbbqqqqffffnn", (0, mode, False)
    for mode in (2, 3):
        yield f"final{mode}", partition.combine, "bbbbbbbbbbb----nn", (0, mode, True)
    yield "compact16384", routes.compact_max, "bfi", (16384,)
    yield "merge_drafts", routes.merge_drafts, "iinn", ()
    yield "post12", blocks._norm_gate, "bbbbn--", (12,)
    yield "vnorm", vision.normalize, "bbbb", ()
    yield "vadd", vision.vadd, "bbbb", (False,)
    yield "vpatch", vision.vadd, "bbbb", (True,)
    yield "vrotate", vision.vrotate, "bfbbb", ()
    yield "mrope", vision.mrope, "ibb", ()
    yield "qkv", blocks._qkv, "bbbbbbbb--i", (False,)
    yield "qkv_s", blocks._qkv, "bbbbbbbb--i", (True,)
    yield "qkv_i", blocks._qkv, "ibbbbbbbbfi", (False,)
    yield "gate", blocks._apply_gate, "bbb", ()
    yield "channel_bf", blocks._channel_gate, "bfffbn", ()
    yield "heads4", blocks._pack_heads, "bbbbn", ()
    yield "decay_bf", blocks._gates, "bfffbn", (False,)
    yield "post_i", blocks._norm_gate, "bibbnbf", (4,)
    for paired in (0, 1):
        yield f"swiglu{paired}", blocks._swiglu, "iqfbf", (bool(paired),)
        yield f"state{paired}", blocks._state_copy, "ffi", (bool(paired), 16)
        yield (
            f"conv{paired}",
            blocks._conv,
            "bbbbni",
            (3 * 2560, bool(paired), 64),
        )
    for b in (512, 1280, 2560, 5120):
        yield f"scale{b}", blocks._rescale, "ibfb", (b,)
    for name, signature in [
        ("embedding", "ibbn"),
        ("read_embed", "ibbbbb"),
        ("join_feature", "bbn"),
        ("rank_max", "bfn"),
        ("select", "fin"),
        ("route", "iiiiiibbnnn"),
        ("draft_pages", "iiinn"),
        ("interleave", "bbb"),
        ("take", "bibn"),
        ("select_final", "bbibb"),
        ("token_at", "iiinn"),
        ("init_draft", "iiiiin"),
        ("save_draft", "ibiibi"),
        ("shift", "iiin"),
    ]:
        yield name, getattr(routes, name), signature, ()
    yield "conv_prefill", routes.conv_prefill, "bbbibnn", (3 * 2560,)
    for add in (0, 1):
        for quant in (0, 1):
            yield f"norm{add}{quant}", routes.norm, "bbbbbqf", (bool(add), bool(quant))
    for width in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16, 20, 24, 28, 32):
        yield f"accept{width}", routes.accept, "iiiiinn", (width,)
        yield (
            f"conv_a{width}",
            blocks._conv_gates,
            "ibbffibffbf",
            (width, False),
        )


def build(job):
    path, index = job
    name, kernel, args, constants = list(variants())[index]
    const = {}
    sig = {}
    for arg, typ in zip(kernel.arg_names, args + "-" * len(constants), strict=True):
        if typ == "-":
            sig[arg] = "constexpr"
            pos = kernel.arg_names.index(arg)
            const[arg] = constants[pos - len(args)] if pos >= len(args) else None
        else:
            sig[arg] = TYPES[typ]
    ast = ASTSource(kernel, signature=sig, constexprs=const)
    compiled = triton.compile(ast, target=GPUTarget("npu", "Ascend910B4", 0))
    m = compiled.metadata
    if (
        m.mix_mode != "aiv"
        or m.is_pure_simt
        or m.program_grid_transforms
        or m.has_unordered_sync_block_lock
    ):
        raise RuntimeError(f"{name}: unsupported launcher ABI {m}")
    (path / (name + ".o")).write_bytes(compiled.asm["npubin"])
    print(name, m.name, len(compiled.asm["npubin"]), flush=True)
    return f"{name} {m.name} {args.replace('-', '')} {int(m.auto_blockify_enabled)}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("-j", type=int, default=4)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.j) as pool:
        lines = list(
            pool.map(build, [(args.output, i) for i, _ in enumerate(variants())])
        )
    (args.output / "index").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
