"""Single-line metadata, byte-bounded rotation, concurrent writes and schema safety."""

import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from qweninfer.api import unsupported
from qweninfer.api.protocol import remove_unknown_fields

ROUTE = "/v1/chat/completions"


class UnsupportedFields(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "unsupported-params.log"
        override = patch.object(unsupported, "LOG_FILE", self.path)
        override.start()
        self.addCleanup(override.stop)

    def test_retention_and_utf8_byte_limit(self):
        self.assertEqual(unsupported.MAX_BYTES, 100 * 1024**2)

        def write(i):
            unsupported.log_unsupported(ROUTE, [f"未知{i}"])

        write(0)
        size = self.path.stat().st_size
        with patch.object(unsupported, "MAX_BYTES", 2 * size):
            write(1)
            self.assertEqual(self.path.stat().st_size, 2 * size)
            self.assertEqual(len(list(self.path.parent.iterdir())), 1)
            for i in range(2, 9):
                write(i)
        self.assertEqual(len(list(self.path.parent.iterdir())), 3)
        for suffix, ids in [("", [8]), (".1", [6, 7]), (".2", [4, 5])]:
            path = Path(str(self.path) + suffix)
            self.assertLessEqual(path.stat().st_size, size * 2)
            entries = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual(
                [r["fields"][0] for r in entries], [f"未知{i}" for i in ids]
            )
            self.assertTrue(
                all(
                    r["level"] == "ERROR" and r["time"] and r["path"] == ROUTE
                    for r in entries
                )
            )

    def test_concurrent_writes_and_escaped_names(self):
        keys = [f'option_{i:02d}\n\r"inject\u0085\u2028\u2029' for i in range(32)]
        unsupported.log_unsupported(ROUTE, ["first"])
        with patch.object(unsupported, "MAX_BYTES", 3100), ThreadPoolExecutor(8) as ex:
            list(ex.map(lambda key: unsupported.log_unsupported(ROUTE, [key]), keys))
        outputs = []
        files = list(self.path.parent.iterdir())
        self.assertLessEqual(len(files), 3)
        self.assertGreater(len(files), 1)
        for path in files:
            self.assertLessEqual(path.stat().st_size, 3100)
            outputs.extend(
                json.loads(s)["fields"][0] for s in path.read_text().splitlines()
            )
        self.assertCountEqual(outputs, ["first", *keys])

    def test_metadata_lengths(self):
        obj = {"x" * 4000: 7, **{f"extra{i}": i for i in range(140)}}
        dropped = remove_unknown_fields(obj)
        self.assertFalse(obj)
        unsupported.log_unsupported(ROUTE, dropped)
        entries = list(map(json.loads, self.path.read_text().splitlines()))
        self.assertEqual(len(entries), 3)
        self.assertCountEqual([k for r in entries for k in r["fields"]], dropped)
        self.assertEqual(max(map(len, dropped)), 128)

    def test_filter_only_option_envelopes(self):
        schema = {"type": "object", "properties": {"vendor": {"type": "string"}}}
        params = {"name": "echo", "parameters": schema, "strict": True, "extra": 1}
        body = {
            "messages": [{"role": "user", "content": "test"}],
            "tools": [{"type": "function", "function": params}],
            "tool_choice": {"type": "function", "function": {"name": "echo", "x": 2}},
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "a", "schema": schema, "x": 3},
            },
            "structured_outputs": {"json": schema, "other": 4},
        }
        ignored = remove_unknown_fields(body)
        self.assertCountEqual(
            ignored,
            [
                "tools[0].function.extra",
                "tool_choice.function.x",
                "response_format.json_schema.x",
                "structured_outputs.other",
            ],
        )
        self.assertIn("vendor", schema["properties"])
        self.assertIs(body["tools"][0]["function"]["parameters"], schema)
        self.assertEqual(remove_unknown_fields(body), [])
