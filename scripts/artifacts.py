"""Verify the ABI 57 bundle, stage the image library and identify installations."""
import argparse
import hashlib
import os
import subprocess
import tarfile
import tempfile
from pathlib import Path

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


def fingerprint(prefix):
    """Bind a successful install to its build inputs and actual installed files."""
    h = hashlib.sha256()
    for base, names in (
        (ROOT, ("install.sh", "build_ops.sh", "scripts", "docker", "operators",
                "VERSION", "NOTICE.md", "csrc", "qweninfer")),
        (prefix, ("app", "lib", "ops")),
    ):
        for name in names:
            root = base / name
            if root.is_symlink() or not root.exists():
                raise SystemExit(f"Missing or linked install path: {root}")
            for path in sorted(root.rglob("*")) if root.is_dir() else [root]:
                if path.is_symlink():
                    raise SystemExit(f"Unexpected symlink: {path}")
                if path.is_dir():
                    continue
                if not path.is_file():
                    raise SystemExit(f"Expected regular file: {path}")
                h.update(os.fsencode(path.relative_to(base)) + b"\0")
                h.update((path.stat().st_mode & 0o7777).to_bytes(2, "big"))
                h.update(hashlib.sha256(path.read_bytes()).digest())
    return h.hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("fetch")
    install = sub.add_parser("stage")
    install.add_argument("archive", type=Path)
    install.add_argument("root", type=Path)
    sub.add_parser("fingerprint").add_argument("prefix", type=Path)
    args = parser.parse_args()
    if args.action == "fetch":
        print(fetch())
    elif args.action == "fingerprint":
        print(fingerprint(args.prefix))
    else:
        stage(args.archive, args.root)
