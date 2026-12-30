"""Build a QwenInfer offline operator installer for Ascend 910B4."""
import argparse
import hashlib
import io
import json
import re
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
NAME = "qweninfer-ops-910b4-aarch64.run"
EXPORTS = {
    "chain.so": ["run_scan"], "collected.so": ["reduce_local"], "decode.so": ["stripes"],
    "join.so": ["joined"], "project.so": ["verify_rows", "apply_verified"], "prompt.so": ["prompt"],
    "rendezvous.so": ["launch_phase"], "small.so": ["small_mm"], "swiglu.so": ["run_gate"],
    "w8.so": ["netinfer_w8_v2"], "words.so": ["head_matmul"],
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def checked_file(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"missing or linked file: {path}")
    return path.read_bytes()


def reference():
    """Reuse the same digest-verified offline bundle as install.sh."""
    archive = subprocess.check_output(
        [sys.executable, str(ROOT / "scripts/artifacts.py"), "fetch"], text=True
    ).strip()
    files = {}
    with tarfile.open(archive, "r:gz") as tf:
        for entry in tf:
            p = Path(entry.name)
            if not entry.isfile():
                continue
            if p.parent.name == "obj" and (p.name == "index" or p.suffix == ".o"):
                name = "obj/" + p.name
            elif p.name in EXPORTS:
                name = "lib/" + p.name
            else:
                continue
            if name in files:
                raise ValueError("duplicate kernel: " + name)
            files[name] = tf.extractfile(entry).read()
    return files


def compiled(path):
    files = {}
    for folder in ("lib", "obj"):
        src = path / folder
        if src.is_symlink() or not src.is_dir():
            raise ValueError(f"missing or linked directory: {src}")
        for p in src.iterdir():
            files[folder + "/" + p.name] = checked_file(p)
    manifest = path / "BINARIES.sha256"
    if manifest.exists():
        sums = dict(row.split("  ", 1)[::-1] for row in checked_file(manifest).decode().splitlines())
        if sums != {k: digest(v) for k, v in files.items()}:
            raise ValueError("compiled files differ from BINARIES.sha256")
    return files


def payload(files):
    entries = {}
    objects = set()
    for row in files.get("obj/index", b"").decode().splitlines():
        key, symbol, signature, flag = row.split()
        if not re.fullmatch(r"[A-Za-z0-9_]+", key) or flag not in ("0", "1"):
            raise ValueError("invalid Triton entry")
        obj = key + ".o"
        entries.setdefault(symbol, []).append(obj)
        if obj in objects:
            raise ValueError("duplicate Triton key")
        objects.add(obj)
    expected = {"obj/index"} | {"obj/" + k for k in objects} | {"lib/" + k for k in EXPORTS}
    if len(entries) != 38 or len(objects) != 90 or set(files) != expected:
        raise ValueError("expected 38 Triton entries, 90 objects and 11 native libraries")
    for name, data in files.items():
        if name != "obj/index":
            machine = 183 if name.endswith(".so") else 0x1029
            if data[:6] != b"\x7fELF\x02\x01" or int.from_bytes(data[18:20], "little") != machine:
                raise ValueError("unexpected kernel architecture: " + name)
    for path in (ROOT / "operators/LICENSES").iterdir():
        files["LICENSES/" + path.name] = checked_file(path)
    files["NOTICE.md"] = checked_file(ROOT / "NOTICE.md")
    meta = {"version": checked_file(ROOT / "VERSION").decode().strip(),
            "abi": 57, "arch": "aarch64", "chip": "Ascend910B4",
            "cann": "9.3.0.P253", "native": EXPORTS, "triton": entries}
    files["operators.json"] = (json.dumps(meta, sort_keys=True, indent=2) + "\n").encode()
    files["SHA256SUMS"] = "".join(f"{digest(b)}  {k}\n" for k, b in sorted(files.items())).encode()
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for path, content in sorted(files.items()):
            info = zipfile.ZipInfo(path)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            z.writestr(info, content, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    return buf.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__, prog="build_ops.sh", allow_abbrev=False)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--compiled", type=Path, metavar="DIR",
                        help="use lib/ and obj/ from operators/build/compile.sh")
    source.add_argument("--from-source", action="store_true",
                        help="compile in the ARM64 image first (requires CATLASS_ROOT)")
    parser.add_argument("--output", type=Path, default=ROOT / "dist" / NAME,
                        help="output .run file (default: dist/" + NAME + ")")
    args = parser.parse_args()
    dest = args.output.absolute()
    if dest.suffix != ".run":
        parser.error("--output must be a .run file")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".ops-") as temp:
        if args.from_source:
            args.compiled = Path(temp) / "build"
            subprocess.run(["bash", str(HERE / "compile.sh"), str(args.compiled)], check=True)
        blob = payload(compiled(args.compiled) if args.compiled else reference())
        script = (HERE / "installer.py").read_text().replace("@PAYLOAD_SHA@", digest(blob))
        header = "#!/bin/sh\nset -eu\nexec python3 -I -B - \"$0\" \"$@\" <<'QWENINFER_END'\n"
        package = (header + script + "\nQWENINFER_END\nexit 1\n# QWENINFER_OPS_PAYLOAD\n").encode() + blob
        run = Path(temp) / dest.name
        run.write_bytes(package)
        run.chmod(0o755)
        subprocess.run(["sh", str(run), "--check"], check=True)
        check = run.with_name(run.name + ".sha256")
        check.write_text(f"{digest(package)}  {dest.name}\n")
        run.replace(dest)
        check.replace(dest.with_name(check.name))
    print(dest)
    print(dest.with_name(dest.name + ".sha256"))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError, tarfile.TarError) as exc:
        raise SystemExit(str(exc))
