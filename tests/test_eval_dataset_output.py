"""Regression tests for failed eval dataset conversions, without downloads."""

import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

from eval_datasets import convert_eval_datasets_to_jsonl as converter


class DatasetOutputTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "sample.jsonl"
        self.args = Namespace(output_path=self.path, max_rows=None)
        self.spec = converter.require_dataset_spec("HuggingFaceH4/mt_bench_prompts")

    def convert(self, rows):
        with patch.object(converter, "iter_dataset_rows", return_value=rows):
            return converter.convert_dataset(self.spec, self.args)

    def test_retry_after_invalid_row(self):
        first = {"prompt": ["hello", "再见"]}
        with self.assertRaisesRegex(ValueError, "row 2"):
            self.convert([first, {"prompt": [""]}])
        self.assertFalse(self.path.exists())

        self.assertEqual(self.convert([first, {"prompt": ["ok"]}]), (self.path, 2))
        lines = self.path.read_text(encoding="utf-8").splitlines()
        self.assertEqual(
            [json.loads(line) for line in lines],
            [{"turns": first["prompt"]}, {"turns": ["ok"]}],
        )

    def test_source_failure_before_first_row(self):
        with patch.object(converter, "iter_dataset_rows", side_effect=OSError("read failed")):
            with self.assertRaisesRegex(OSError, "read failed"):
                converter.convert_dataset(self.spec, self.args)
        self.assertFalse(self.path.exists())

    def test_existing_output_is_untouched(self):
        self.path.write_bytes(b"previous result\n")
        with patch.object(converter, "iter_dataset_rows") as rows:
            with self.assertRaises(FileExistsError):
                converter.convert_dataset(self.spec, self.args)
            rows.assert_not_called()
        self.assertEqual(self.path.read_bytes(), b"previous result\n")
