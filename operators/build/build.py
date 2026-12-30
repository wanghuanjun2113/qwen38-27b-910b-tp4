"""Pack verified C17 kernels from a fresh build or the pinned C17 release."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import tarfile
import zipfile

version = "17_guarded_state"
source = "candidates/" + version + "/"
objects = f"cache/{version}/obj/"
native = source + "native/catlass/"
release_hash = "1086a00ec1ce98610e54d40c4d50e052d47185b9b9bec9a1ef4f299a95e45f5b"
exports = {
    "chain": ["run_scan"], "collected": ["reduce_local"], "decode": ["stripes"],
    "join": ["joined"], "project": ["verify_rows", "apply_verified"], "prompt": ["prompt"],
    "rendezvous": ["launch_phase"], "small": ["small_mm"], "swiglu": ["run_gate"],
    "w8": ["netinfer_w8_v2"], "words": ["head_matmul"],
}
digest = lambda b: hashlib.sha256(b).hexdigest()


def payload(archive, compiled=None):
    if digest(archive) != release_hash:
        raise SystemExit("Expected the original ABI 57 C17 release archive")
    data = {}
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tar:
        def read(path):
            return tar.extractfile(f"qwen38_tp4_{version}/" + path).read()

        sums = read("CHECKSUMS")
        files = {p: h for h, p in (r.split("  ") for r in sums.decode().splitlines())}
        for path, sha in files.items():
            if path.startswith(objects):
                name = "obj/" + path[len(objects):]
            elif path.startswith(native) and path.endswith(".so"):
                name = "lib/" + path[len(native):]
            elif path.startswith(native + "LICENSES/"):
                name = path[len(native):]
            elif path == source + "NOTICE.md":
                name = "NOTICE.md"
            else:
                continue
            # A source build must supply all kernels. Never fall back to a
            # shipped binary when a compiled file is missing or incompatible.
            if compiled is not None and name.startswith(("lib/", "obj/")):
                artifact = compiled / name
                if not artifact.is_file() or artifact.is_symlink():
                    raise SystemExit(f"Missing C17 build artifact: {artifact}")
                data[name] = artifact.read_bytes()
            else:
                data[name] = read(path)
            if digest(data[name]) != sha:
                raise SystemExit(f"C17 checksum mismatch: {name}")
        data["metadata/CHECKSUMS"] = sums
        data["metadata/app.README.md"] = read("README.md")
        data["metadata/candidate.SHA256SUMS"] = read(source + "SHA256SUMS")
    aiv = {}
    for line in data["obj/index"].decode().splitlines():
        key, symbol, signature, flag = line.split()
        aiv.setdefault(symbol, []).append(key + ".o")
    obj = [x for variants in aiv.values() for x in variants]
    if len(aiv) != 38 or len(set(obj)) != 90 or len(obj) != 90:
        raise ValueError("Unexpected Triton index")
    if set("obj/" + x for x in obj) != {k for k in data if k.endswith(".o")}:
        raise ValueError("AOT index mismatch")
    if set("lib/" + x + ".so" for x in exports) != {k for k in data if k.endswith(".so")}:
        raise ValueError("Missing native library")
    meta = {"version": "C17", "abi": 57, "arch": "aarch64", "chip": "Ascend910B4",
            "cann": "9.3.0.P253", "archive_sha256": release_hash,
            "native": {k + ".so": v for k, v in exports.items()}, "triton": aiv}
    data["operators.json"] = (json.dumps(meta, indent=2, sort_keys=True) + "\n").encode()
    data["SHA256SUMS"] = "".join(f"{digest(b)}  {p}\n" for p,b in sorted(data.items())).encode()
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for path, content in sorted(data.items()):
            info = zipfile.ZipInfo(path)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            z.writestr(info, content, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    return buf.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compiled", type=Path, metavar="DIR",
                        help="read lib/ and obj/ directly from compile.sh output")
    parser.add_argument("archive", type=Path, help="release/qwen38-910b4-tp4-17_guarded_state.tar.gz")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    blob = payload(args.archive.read_bytes(), args.compiled)
    script = Path(__file__).with_name("installer.py").read_text(encoding="utf-8")
    script = script.replace("@PAYLOAD_SHA@", digest(blob))
    header = "#!/bin/sh\nset -eu\nexec python3 -I -B - \"$0\" \"$@\" <<'C17_END_PY'\n"
    package = (header + script + "\nC17_END_PY\nexit 1\n# C17_OPS_PAYLOAD\n").encode() + blob
    dest = args.output
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(package)
    dest.chmod(0o755)
    dest.with_name(dest.name + ".sha256").write_text(f"{digest(package)}  {dest.name}\n")
    print(f"{dest.name}  {len(package)} bytes  {digest(package)}")


if __name__ == "__main__":
    main()
