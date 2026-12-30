"""Partition the proposal-only head across ranks. Keep a disjoint tail for control tokens."""

import argparse
import os
from pathlib import Path

import numpy as np

TP = 4
SHARD = 62080
H = 5120
TAIL = 512
CJK_START = 95712
CJK_SIZE = 24576


def proposal_ids(size):
    # One fixed, sorted vocabulary. All four ranks take the same number of
    # columns. The final model still scores every token in the original head.
    return np.concatenate(
        (
            np.arange(size * TP - TAIL - CJK_SIZE, dtype="<i4"),
            np.arange(CJK_START, CJK_START + CJK_SIZE, dtype="<i4"),
            np.arange(TP * SHARD - TAIL, TP * SHARD, dtype="<i4"),
        )
    )


SIZES = (16384,)


def heads(src, rank):
    idx = {}
    for row in (src / f"{rank}.idx").read_text().splitlines():
        key, at, size = row.split()
        idx[key] = int(at), int(size)
    data = src / f"{rank}.bin"
    a, n = idx["mtp.head"]
    b, m = idx["mtp.head.s"]
    assert n == H * SHARD and m == 2 * SHARD
    return np.memmap(
        data, "i1", mode="r", offset=a, shape=(SHARD // 32, H, 32)
    ), np.memmap(data, "<u2", mode="r", offset=b, shape=(SHARD,))


def pack(src, dest):
    weights, scales = zip(*(heads(src, rank) for rank in range(TP)))
    tmp = dest.with_name(f"{dest.name}.tmp-{os.getpid()}")
    tmp.mkdir(parents=True)
    for r in range(TP):
        path = tmp / f"{r}.bin"
        index = []
        with path.open("wb") as f:

            def put(key, data):
                at = f.tell()
                data.tofile(f)
                index.append(f"{key} {at} {data.nbytes}\n")
                f.write(bytes(-f.tell() % 4096))

            for size in SIZES:
                ids = proposal_ids(size)[size * r : size * (r + 1)]
                key = f"short{size}"
                wt = np.empty((size // 32, H, 32), np.int8)
                scale = np.empty(size, dtype="<u2")
                for j in range(TP):
                    sel = (ids // SHARD) == j
                    group = sel[::32]
                    assert np.all(sel == group.repeat(32))
                    if np.any(sel):
                        wt[group] = weights[j][(ids[::32][group] % SHARD) // 32]
                        scale[sel] = scales[j][ids[sel] % SHARD]
                put(key, wt)
                put(key + ".s", scale)
                put(key + ".ids", ids)
                sample = np.arange(0, size, 97)
                for j in sample:
                    part, col = divmod(int(ids[j]), SHARD)
                    assert np.array_equal(
                        wt[j // 32, :, j % 32], weights[part][col // 32, :, col % 32]
                    )
                    assert scale[j] == scales[part][col]
        (tmp / f"{r}.idx").write_text("".join(index))
        print(r, path.stat().st_size, flush=True)
    tmp.rename(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    options = parser.parse_args()
    pack(options.source, options.destination)
