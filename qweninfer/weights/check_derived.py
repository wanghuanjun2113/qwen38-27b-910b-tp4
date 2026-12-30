"""Cross-check the deliberately derived (non-source) text tensors with torch on CPU."""

import json
import os
import sys
from pathlib import Path


def check(model, images):
    os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    import torch
    from safetensors import safe_open

    torch.set_num_threads(3)
    idx = json.loads((model / "quant_model_weights.safetensors.index.json").read_text())
    head = model / idx["weight_map"]["lm_head.weight"]
    theta = 1 / (10_000_000 ** (torch.arange(0, 64, 2, dtype=torch.float32) / 64))
    phase = torch.outer(torch.arange(262272, dtype=torch.float32), theta)
    reference = torch.cat((phase.cos(), phase.sin()), dim=1).bfloat16()
    with safe_open(head, framework="pt", device="cpu") as f:
        weights = f.get_slice("lm_head.weight")
        for rank in range(4):
            offset = {
                k: (int(a), int(b))
                for k, a, b in (r.split() for r in (images / f"{rank}.idx").read_text().splitlines())
            }
            path = str(images / f"{rank}.bin")
            data = torch.from_file(path, shared=False, size=Path(path).stat().st_size, dtype=torch.uint8)

            def view(key, dtype):
                pos, n = offset[key]
                return data[pos : pos + n].view(dtype)

            actual = view("rope", torch.bfloat16).reshape(-1, 64)
            diff = (reference.float() - actual.float()).abs()
            assert torch.isfinite(actual).all()
            assert torch.equal(reference, actual)
            # Reconstruct rows of the transposed int8 head in blocks of vocabulary entries.
            q = view("mtp.head", torch.int8).reshape(62080 // 32, 5120, 32)
            scale = view("mtp.head.s", torch.bfloat16)
            for start in range(0, 62080, 1024):
                count = min(62080 - start, 1024)
                base = start + rank * 62080
                original = weights[base : base + count].float()
                sq = original.abs().amax(dim=1) / 127
                target = torch.round(original / torch.where(sq == 0, 1, sq)[:, None]).to(torch.int8)
                actual_q = q[start // 32 : (start + count) // 32].transpose(1, 2).reshape(count, 5120)
                assert torch.equal(target, actual_q)
                assert torch.equal(scale[start : start + count], sq.bfloat16())
            print(
                json.dumps(
                    dict(
                        rank=rank,
                        draft_head_equal=True,
                        rotary_elements=diff.numel(),
                        different=int((diff > 0).sum()),
                        max_abs=float(diff.max()),
                    )
                ),
                flush=True,
            )


if __name__ == "__main__":
    check(*map(Path, sys.argv[1:]))
