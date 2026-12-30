"""C17 standalone, rootless, direct-launch kernel installer."""
import argparse
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import zipfile

SHA = "@PAYLOAD_SHA@"
VERSION = "17_guarded_state"
SRC = f"candidates/{VERSION}/"
NATIVE = SRC + "native/catlass/"
OBJ = f"cache/{VERSION}/obj/"
BANNER = "Qwen3.8 C17 / ABI 57 / Linux aarch64 / Ascend910B4 / CANN 9.3.0.P253"
digest = lambda b: hashlib.sha256(b).hexdigest()


def require(ok, message):
    if not ok:
        raise SystemExit("C17: " + message)


def hashes(manifest):
    return {name: sha for sha, name in (row.split("  ") for row in manifest.decode().splitlines())}


def unpack(run):
    blob = run.read_bytes().partition(b"\n# C17_OPS_PAYLOAD\n")[2]
    require(digest(blob) == SHA, "invalid or truncated payload")
    with zipfile.ZipFile(io.BytesIO(blob)) as archive:
        files = {k: archive.read(k) for k in archive.namelist()}
    sums = hashes(files["SHA256SUMS"])
    require(set(files) == set(sums) | {"SHA256SUMS"}, "inconsistent manifest")
    for k, sha in sums.items():
        require(digest(files[k]) == sha, "checksum failed: " + k)
    return files


def app_files(files, repo):
    # The release manifest, not the source directory, selects and pins every file.
    result = {"CHECKSUMS": files["metadata/CHECKSUMS"],
              "README.md": files["metadata/app.README.md"]}
    for key, expected in hashes(result["CHECKSUMS"]).items():
        if key.startswith(OBJ):
            data = files["obj/" + key[len(OBJ):]]
        elif key.startswith(NATIVE) and key.endswith(".so"):
            data = files["lib/" + key[len(NATIVE):]]
        elif key.startswith(NATIVE + "LICENSES/"):
            data = files[key[len(NATIVE):]]
        elif key == SRC + "NOTICE.md":
            data = files["NOTICE.md"]
        elif key == SRC + "SHA256SUMS":
            data = files["metadata/candidate.SHA256SUMS"]
        else:
            p = repo / key
            require(p.is_file() and p.resolve() == p, "missing or linked C17 source: " + key)
            data = p.read_bytes()
        require(digest(data) == expected, "wrong C17 source or ABI: " + key)
        result[key] = data
    return result


def file_mode(key):
    return 0o755 if key.endswith((".sh", ".so")) else 0o644


def verify_tree(dest, files):
    require(dest.is_dir() and not dest.is_symlink(), "missing or linked directory: " + str(dest))
    found = set()
    for p in dest.rglob("*"):
        require(not p.is_symlink(), "unexpected link: " + str(p))
        if p.is_dir():
            continue
        k = p.relative_to(dest).as_posix()
        require(p.is_file() and k in files, "unexpected file: " + str(p))
        require(p.read_bytes() == files[k], "content mismatch: " + str(p))
        require(p.stat().st_mode & 0o7777 == file_mode(k), "mode mismatch: " + str(p))
        found.add(k)
    require(found == set(files), "missing files: " + ", ".join(sorted(set(files)-found)[:3]))


def verify_libs(dest, info):
    lib = dest / "lib"
    env = dict(os.environ, LD_LIBRARY_PATH=str(lib) + ":" + os.environ.get("LD_LIBRARY_PATH", ""))
    for name, entries in info["native"].items():
        p = str(lib / name)
        deps = subprocess.check_output(["ldd", p], text=True, env=env)
        require("not found" not in deps, "missing library dependency in " + name)
        syms = subprocess.check_output(["nm", "-D", "--defined-only", p], text=True)
        names = {row.split()[-1] for row in syms.splitlines() if row.strip()}
        require(set(entries) <= names, "missing entry point in " + name)


def main():
    parser = argparse.ArgumentParser(prog=Path(sys.argv[1]).name, description=BANNER,
                                     allow_abbrev=False)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--list", action="store_true", help="list the 50 operator entries")
    group.add_argument("--check", action="store_true", help="verify embedded files without installing")
    group.add_argument("--verify", action="store_true", help="verify the existing ops and optional app")
    parser.add_argument("--install-path", type=Path, metavar="PREFIX",
                        help="absolute directory, installs to PREFIX/ops")
    parser.add_argument("--with-c17", type=Path, metavar="REPO",
                        help="also assemble PREFIX/app from a matching C17 checkout")
    options = parser.parse_args(sys.argv[2:])
    if len(sys.argv) == 2:
        parser.print_help()
        return
    files = unpack(Path(sys.argv[1]))
    info = json.loads(files["operators.json"])
    print(BANNER)
    print("38 Triton entries / 90 AOT objects / 12 native entries / 11 shared libraries")
    if options.check or options.list:
        require(not options.with_c17 and not options.install_path, "use --check or --list alone")
        if options.list:
            for name, entries in info["triton"].items():
                print(f"Triton   {name:24s} {len(entries)} specialization(s)")
            for name, entries in info["native"].items():
                for op in entries:
                    print(f"Native   {op:24s} {name}")
        print("Payload OK")
        return
    root = options.install_path
    require(root and root.is_absolute() and ".." not in root.parts and root.resolve() != Path("/"),
            "use --install-path with an absolute non-root directory")
    require(not root.is_symlink() and ":" not in str(root), "invalid prefix")
    require(platform.system() == "Linux" and platform.machine() == info["arch"],
            "requires the ARM64 Linux C17 image")
    require(Path("/usr/local/Ascend/cann").resolve() == Path("/usr/local/Ascend/cann-9.3.0.P253"),
            "requires CANN 9.3.0.P253")
    require(not (options.verify and options.with_c17), "verify without --with-c17")
    root = root.resolve()
    trees = {"ops": files}
    if options.with_c17:
        trees["app"] = app_files(files, options.with_c17.resolve())
    if options.verify and ((root / "app").exists() or (root / "app").is_symlink()):
        trees["app"] = app_files(files, root / "app")
    if not options.verify:
        root.mkdir(parents=True, exist_ok=True)
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pending = {}
        for name, tree in trees.items():
            dst = root / name
            if options.verify or dst.exists() or dst.is_symlink():
                verify_tree(dst, tree)
            else:
                pending[name] = tree
        with tempfile.TemporaryDirectory(dir=root if pending else None, prefix=".c17-") as tmp:
            for name, tree in pending.items():
                for rel, data in tree.items():
                    p = Path(tmp) / name / rel
                    p.parent.mkdir(exist_ok=True, parents=True)
                    p.write_bytes(data)
                    p.chmod(file_mode(rel))
                verify_tree(Path(tmp) / name, tree)
            verify_libs((Path(tmp) if "ops" in pending else root) / "ops", info)
            for name in pending:
                (Path(tmp) / name).rename(root / name)
            for name in trees:
                print(("Installed " if name in pending else "Verified ") + str(root / name))
    finally:
        os.close(fd)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError, zipfile.BadZipFile) as exc:
        raise SystemExit(f"C17: {exc}")
