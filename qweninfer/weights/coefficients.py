"""Keep the four Gemma RMS scale vectors in their checkpoint form."""

import os
import sys
from pathlib import Path

from .pack import Image, Source


def write(model, dest):
    path = dest.with_name(f"{dest.name}.tmp-{os.getpid()}")
    source = Source(model)
    path.mkdir(parents=True, exist_ok=True)
    for rank in range(4):
        dst = Image(path, rank)
        for key, name in (
            ("l0.in", "model.language_model.layers.0.input_layernorm"),
            ("mtp.embed", "mtp.pre_fc_norm_embedding"),
            ("mtp.hidden", "mtp.pre_fc_norm_hidden"),
            ("l64.in", "mtp.layers.0.input_layernorm"),
        ):
            dst.put(key + ".raw", source[name + ".weight"])
        dst.close()
    path.rename(dest)


if __name__ == "__main__":
    write(*map(Path, sys.argv[1:]))
