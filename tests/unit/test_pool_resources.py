"""Synthetic procfs/sysfs. No host mounts, accelerator or Docker needed."""

import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from qweninfer.cache import resources as res
from qweninfer.cache.pool import PrefixPool
from qweninfer.cache.resources import MIB


class PoolResources(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def write(self, name, body):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body)
        return path

    def test_available_not_free_cgroup_limits(self):
        info = self.write("meminfo", "MemFree: 128 kB\nMemAvailable: 102400 kB\n")
        self.assertEqual(res.available_memory(info, self.root), 100 * MIB)
        self.write("memory/memory.limit_in_bytes", str(90 * MIB))
        self.write("memory/memory.usage_in_bytes", str(10 * MIB))
        self.assertEqual(res.available_memory(info, self.root), 80 * MIB)
        self.write("memory.max", "max")
        self.assertEqual(res.available_memory(info, self.root), 100 * MIB)
        self.write("memory.max", str(50 * MIB))
        self.write("memory.current", str(40 * MIB))
        self.assertEqual(res.available_memory(info, self.root), 10 * MIB)
        self.write("memory.current", str(55 * MIB))
        self.assertEqual(res.available_memory(info, self.root), 0)

    def test_block_devices_and_mount_filter(self):
        self.write("ssd/queue/rotational", "0\n")
        self.write("ssd/part/partition", "1\n")
        self.write("dev/8:1/queue/rotational", "1\n")
        (self.root / "dev/8:2").symlink_to(self.root / "ssd/part")
        info = self.write(
            "mountinfo",
            r"""31 1 8:1 / /rotating rw - ext4 /dev/sda rw
32 1 8:2 / /boot rw - ext4 /dev/sdb1 rw
33 1 8:2 / /not-writable ro - xfs /dev/sdb1 ro
34 1 8:2 / /cache\040one rw,relatime - xfs /dev/sdb1 rw
35 1 8:2 / /fake rw - tmpfs none rw
36 1 8:2 / /net rw - nfs x:/ rw
37 1 1:3 / /unknown rw - ext4 /dev/vda rw
""",
        )
        self.assertEqual(
            list(res.ssd_mounts(info, self.root / "dev")), [Path("/cache one")]
        )

    def test_largest_available_not_largest_total(self):
        small, large = self.root / "large", self.root / "small"
        small.mkdir()
        large.mkdir()
        with (
            patch.object(res, "ssd_mounts", return_value=[small, large]),
            patch.object(res, "disk_free", side_effect=[23, 897]),
        ):
            self.assertEqual(res.choose_disk(), large)
        with (
            patch.object(res, "ssd_mounts", return_value=[small]),
            patch.object(res, "disk_free", side_effect=OSError),
        ):
            self.assertIsNone(res.choose_disk())
        self.assertEqual(res.choose_disk(large), large.resolve())
        with self.assertRaises(ValueError):
            res.choose_disk("relative")

    def test_instance_wide_budgets_and_disabling(self):
        self.assertEqual(
            res.budget("auto", 101 * MIB + 99, 70), (70 * MIB, 31 * MIB + 99)
        )
        self.assertEqual(res.budget(22, 400 * MIB, 80), (22 * MIB, 0))
        args = SimpleNamespace(dram_mib="auto", ssd_mib="auto")
        native = SimpleNamespace(prefix_layout=lambda: (4096, 8192))
        with (
            patch("qweninfer.cache.pool.choose_disk", return_value=self.root),
            patch("qweninfer.cache.pool.available_memory", return_value=100 * MIB),
            patch("qweninfer.cache.pool.disk_free", return_value=200 * MIB),
        ):
            p = PrefixPool.create(native, Counter(), args)
        self.assertEqual((p.dram.capacity, p.ssd.capacity), (70 * MIB, 160 * MIB))
        self.assertEqual((p.dram.used, p.ssd.used, p.window_bytes), (0, 0, 0))
        self.assertEqual(list(self.root.iterdir()), [])
        args.dram_mib = 0
        with patch("qweninfer.cache.pool.choose_disk", return_value=None):
            self.assertIsNone(PrefixPool.create(native, Counter(), args))
            args.ssd_mib = 12
            with self.assertRaises(ValueError):
                PrefixPool.create(native, Counter(), args)
        args.ssd_mib = 0
        self.assertIsNone(PrefixPool.create(None, Counter(), args))

    def test_file_limit_keeps_headroom_for_clients(self):
        with (
            patch.object(res.resource, "getrlimit", return_value=(64, 1024)),
            patch.object(res.os, "listdir", return_value=list(range(45))),
        ):
            self.assertEqual(res.ssd_file_limit(), 9)
            self.assertEqual(res.ssd_file_limit(4), 11)
        with (
            patch.object(res.resource, "getrlimit", return_value=(32, 32)),
            patch.object(res.os, "listdir", return_value=list(range(32))),
        ):
            self.assertEqual(res.ssd_file_limit(), 0)

    def test_parse(self):
        for value in ("-1", "01", "1.0", "", "10G", " 1", "Auto", "1000000000000"):
            with self.assertRaises(ValueError):
                res.limit(value)
        for value, expected in (("0", 0), ("auto", "auto"), ("100", 100)):
            self.assertEqual(res.limit(value), expected)
