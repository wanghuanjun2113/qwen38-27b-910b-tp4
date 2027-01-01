"""Exercise host-side option selection without Docker, hardware or shared locks."""

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from qweninfer.engine.scheduler import CHUNK, WIDTHS

ROOT = Path(__file__).resolve().parents[2]


class StartOptions(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        for name in ("start.sh", "configs/default.env", "qweninfer/api/paths.py"):
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(ROOT / name, self.root / name)
        # Replace just the Docker boundary. Never touch a host device or lock.
        docker = self.root / "docker"
        docker.mkdir()
        (docker / "common.sh").write_text(
            'root=$PWD; data=$PWD/data\ndie() { echo "$*" >&2; exit 1; }\ncheck_image() { :; }\n'
        )
        (docker / "run.sh").write_text(
            'echo "$SINGLE_TENANT $PREFIX_CHECKPOINTS $WIDTH $CHUNK $EAGER $PAGES $PORT $DEVICES $cpus"\n'
        )
        for f in ("lib/core.so", "lib/plan.so", "app/VERSION", "ops/obj/index"):
            path = self.root / "data" / f
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("test")
        (self.root / "quant_model_weights.safetensors.index.json").write_text("{}")
        self.keys = self.root / "keys with spaces.json"
        self.keys.write_text('{"test":"one"}')

    def launch(self, *args, valid=True, **env):
        result = subprocess.run(
            ["bash", "start.sh", *map(str, args)],
            cwd=self.root,
            text=True,
            capture_output=True,
            env={"PATH": os.environ["PATH"], "MODEL_DIR": str(self.root), **env},
        )
        self.assertEqual(result.returncode == 0, valid, result.stderr)
        return result.stdout.strip().split()

    def test_performance_defaults(self):
        self.assertEqual(
            self.launch(),
            ["1", "16", "32", "18432", "0", "6849", "19094", "4,5,6,7", "0-127"],
        )
        self.assertEqual(
            self.launch("--devices", "0,1,2,3", "--port", 19090)[-3:],
            ["19090", "0,1,2,3", "128-255"],
        )

    def test_api_prefix(self):
        (self.root / "docker/run.sh").write_text('echo "$API_PREFIX"\n')
        self.assertEqual(self.launch(), ["/rest/netrsn/v1/netrsn-qwenlarge"])
        self.assertEqual(self.launch(API_PREFIX="/test/a/"), ["/test/a"])
        self.assertEqual(self.launch(API_PREFIX=""), [])
        self.assertEqual(self.launch("--api-prefix=/team/"), ["/team"])
        self.assertEqual(self.launch("--api-prefix", "", API_PREFIX="/test"), [])
        self.assertEqual(self.launch("--api-prefix", "/p/v1///", API_PREFIX="/a"), ["/p/v1"])
        self.launch("--api-prefix", valid=False)
        for bad in (
            "relative", "/", "//host", "/a//b", "/.", "/a/../b", "/x?a",
            "/{id}", "/a\nb", "/a b", "/a#b", "/a\\b", "/bad%2Fpath",
        ):
            self.launch("--api-prefix", bad, valid=False)

    def test_python_api_prefix(self):
        from qweninfer.__main__ import main

        for flags, want in (([], ""), (["--api-prefix", "/prefix/"], "/prefix")):
            with (
                patch.object(sys, "argv", ["qweninfer", *flags]),
                patch("qweninfer.__main__.serve", new_callable=AsyncMock) as serve,
            ):
                main()
                self.assertEqual(serve.await_args.args[0].api_prefix, want)
        with (
            patch.object(sys, "argv", ["qweninfer", "--api-prefix", "/bad%2fpath"]),
            patch("sys.stderr"),
            patch("qweninfer.__main__.serve", new_callable=AsyncMock) as serve,
            self.assertRaises(SystemExit),
        ):
            main()
        serve.assert_not_awaited()

    def test_thinking_options(self):
        (self.root / "docker/run.sh").write_text('echo "$ENABLE_THINKING"\n')
        self.assertEqual(self.launch(), ["0"])
        self.assertEqual(self.launch(ENABLE_THINKING="1"), ["1"])
        self.assertEqual(self.launch("--enable-thinking", ENABLE_THINKING="0"), ["1"])
        self.assertEqual(
            self.launch("--no-enable-thinking", ENABLE_THINKING="1"), ["0"]
        )
        self.launch(ENABLE_THINKING="yes", valid=False)

    def test_python_thinking_options(self):
        from qweninfer.__main__ import main

        for flags, want in (
            ([], False),
            (["--enable-thinking"], True),
            (["--no-enable-thinking"], False),
        ):
            with (
                patch.object(sys, "argv", ["qweninfer", *flags]),
                patch("qweninfer.__main__.serve", new_callable=AsyncMock) as serve,
            ):
                main()
                self.assertIs(serve.await_args.args[0].enable_thinking, want)

    def test_pool_options(self):
        (self.root / "docker/run.sh").write_text(
            'echo "$DRAM_MIB $SSD_MIB ${SSD_DIR:-default}"\n'
        )
        self.assertEqual(self.launch(), ["auto", "0", "default"])
        self.assertEqual(self.launch("--ssd-dir", "/nvme"), ["auto", "0", "/nvme"])
        self.assertEqual(self.launch("--ssd-mib", "auto")[:2], ["auto", "auto"])
        self.assertEqual(self.launch("--dram-mib", 0)[:2], ["0", "0"])
        self.assertEqual(
            self.launch("--dram-mib", 0, "--ssd-mib", 0, SSD_MIB="auto")[:2], ["0", "0"]
        )
        self.assertEqual(
            self.launch("--dram-mib", 320, "--ssd-dir", "/nvme", SSD_MIB="1024"),
            ["320", "1024", "/nvme"],
        )
        for args in (("--no-single-tenant",), ("--prefix-checkpoints", 0)):
            self.assertEqual(self.launch(*args, DRAM_MIB="200")[:2], ["0", "0"])
        self.assertEqual(self.launch("--tenant-keys", self.keys)[:2], ["auto", "0"])
        for opt in ("--dram-mib", "--ssd-mib"):
            for invalid in ("-1", "01", "3.5", "1G", "auto ", "1234567890123"):
                self.launch(opt, invalid, valid=False)
        for path in ("dir", "/path:/container", "/path\ninjected"):
            self.launch("--ssd-dir", path, valid=False)

    def test_python_pool_defaults(self):
        from qweninfer.__main__ import main

        for flags, expected in (
            ([], ("auto", 0)),
            (["--dram-mib", "0"], (0, 0)),
            (["--ssd-dir", "/nvme"], ("auto", 0)),
            (["--ssd-mib", "auto"], ("auto", "auto")),
            (["--dram-mib", "0", "--ssd-mib", "1024"], (0, 1024)),
        ):
            with (
                patch.object(sys, "argv", ["qweninfer", "--single-tenant", *flags]),
                patch("qweninfer.__main__.serve", new_callable=AsyncMock) as serve,
            ):
                main()
                args = serve.await_args.args[0]
                self.assertEqual((args.dram_mib, args.ssd_mib), expected)

    def test_isolation(self):
        for args, env in [(("--no-single-tenant",), {}), ((), {"SINGLE_TENANT": "0"})]:
            self.assertEqual(self.launch(*args, **env)[:2], ["0", "0"])
        self.assertEqual(
            self.launch("--single-tenant", SINGLE_TENANT="0")[:2], ["1", "16"]
        )
        self.assertEqual(self.launch("--tenant-keys", self.keys)[:2], ["0", "16"])
        self.assertEqual(self.launch(TENANT_KEYS=str(self.keys))[:2], ["0", "16"])
        self.launch("--tenant-keys", self.keys, "--single-tenant", valid=False)
        self.launch("--single-tenant", "--tenant-keys", self.keys, valid=False)
        self.launch(TENANT_KEYS="", valid=False)
        self.launch("--tenant-keys", "missing", valid=False)
        self.launch(SINGLE_TENANT="true", valid=False)

    def test_overrides(self):
        got = self.launch(
            "--width",
            1,
            "--chunk",
            4096,
            "--prefix-checkpoints",
            8,
            "--eager",
            "--pages",
            2048,
            WIDTH="7",
            PREFIX_CHECKPOINTS="9",
        )
        self.assertEqual(got[:6], ["1", "8", "1", "4096", "1", "2048"])
        self.assertEqual(self.launch("--prefix-checkpoints", 0)[:2], ["1", "0"])
        for k in WIDTHS:
            self.assertEqual(self.launch("--width", k)[2], str(k))
        for name, val in (
            ("width", 0),
            ("width", 11),
            ("chunk", 0),
            ("chunk", CHUNK + 1),
            ("prefix-checkpoints", 257),
            ("prefix-checkpoints", -1),
            ("pages", 1024),
            ("port", 65536),
            ("devices", "0,1,6,7"),
        ):
            self.launch("--" + name, val, valid=False)


class InstallIdentity(unittest.TestCase):
    def test_install_fingerprint_tracks_inputs_and_outputs(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for tree in (
                "scripts",
                "docker",
                "operators",
                "csrc",
                "qweninfer",
                "app",
                "lib",
                "ops",
            ):
                (root / tree).mkdir()
                (root / tree / "file").write_text(tree)
            for file in (
                "VERSION",
                "NOTICE.md",
                "install.sh",
                "build_ops.sh",
                "scripts/artifacts.py",
            ):
                shutil.copy(ROOT / file, root / file)

            def fingerprint():
                return subprocess.check_output(
                    [
                        sys.executable,
                        "-B",
                        str(root / "scripts/artifacts.py"),
                        "fingerprint",
                        str(root),
                    ]
                )

            before = fingerprint()
            (root / "weights").mkdir()
            (root / "weights/cache").write_text("not a build input")
            self.assertEqual(fingerprint(), before)
            for tree in ("qweninfer", "csrc", "lib", "ops", "app"):
                path = root / tree / "file"
                path.write_text("changed")
                self.assertNotEqual(fingerprint(), before)
                path.write_text(tree)
            self.assertEqual(fingerprint(), before)
