"""Locate a verified ABI 57 bundle and stage only its Linux/AArch64 libraries."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[1]
COMMIT = "20d1f03f52d6def08e6cc2cd1a65cafb2d38d8ab"
OLD = "release-c18/qwen38-910b4-tp4-18_tool_calling.tar.gz"
SHA = "d1946989681eccd167b59e5e1b4ee91cba9704817b1baf9ed4de7c8f2f9432db"
NAME = "qweninfer-abi57-910b4-aarch64.tar.gz"


def verify(path):
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
        raise SystemExit(f"Missing or incorrect ABI 57 archive: {path}")
    return path.resolve()


def fetch():
    supplied = os.getenv("QWENINFER_ARCHIVE")
    if supplied:
        return verify(Path(supplied))
    dest = ROOT / "dist" / NAME
    if dest.exists():
        return verify(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    # A full clone contains this immutable artifact, including on an offline host.
    git = ["git", "-C", str(ROOT)]
    if subprocess.run(git + ["cat-file", "-e", COMMIT], stderr=subprocess.DEVNULL).returncode:
        subprocess.run(git + ["fetch", "--no-tags", "--depth=1", "origin", COMMIT], check=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        staged = Path(tmp) / NAME
        with staged.open("wb") as out:
            subprocess.run(git + ["show", f"{COMMIT}:{OLD}"], stdout=out, check=True)
        verify(staged).replace(dest)
    return dest


def stage(path, root):
    prefix = "qwen38_tp4_18_tool_calling/"
    src = prefix + "candidates/18_tool_calling/"
    with tarfile.open(verify(path), "r:gz") as archive:
        dest = root / "lib"
        dest.mkdir(parents=True, exist_ok=True)
        # Build the core and plan together: the legacy plan embeds the old
        # library search path. Only the image library is location independent.
        with (dest / "resize.so").open("xb") as fd:
            fd.write(archive.extractfile(src + "build/resize.so").read())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("fetch")
    install = sub.add_parser("stage")
    install.add_argument("archive", type=Path)
    install.add_argument("root", type=Path)
    args = parser.parse_args()
    if args.action == "fetch":
        print(fetch())
    else:
        stage(args.archive, args.root)
